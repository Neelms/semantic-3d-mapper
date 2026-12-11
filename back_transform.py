"""Fuse a TUM sequence into one colored point cloud, with ground-truth poses.

Depth comes from the sensor (--depth gt, the default) or from a metric model's cached predictions
(--depth dav2_metric_small, ...), scaled by that model's held-out scale for this sequence, read from
outputs/depth_ladder/<model>[_fp16]/ladder_absrel.csv (run depth_ladder.py first).
Poses, frames, back-projection and voxel size are identical for every depth source, so any
difference between the maps comes from depth alone.

Usage (from the repo root):
    python back_transform.py --seq fr1_xyz                                           # sensor depth
    python back_transform.py --seq fr1_xyz --every 1 --no-view                       # reference map, all frames
    python back_transform.py --seq fr1_xyz --kf-dist 0.10 --kf-angle 10 --no-view    # motion keyframes
    python back_transform.py --seq fr1_xyz --depth dav2_metric_small --precision fp16
    python back_transform.py --seq fr1_xyz --depth dav2_metric_small --precision fp16 --pixels all
Writes outputs/maps/<seq>/<seq>_<depth>_every<N>_max<D>m[_scale-x][_fp16][_all][_edge<A>][_tsdf<T>cm].ply, or _kf<d>m<angle>deg with motion keyframes.
Prints the move (m) and turn (deg) between kept frames either way.
"""
import argparse
import csv
import time

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation as R

import config
from models import MODELS, METRIC_MODELS
from depth_ladder import fit_scale
from tsdf import TSDF


def read_rows(root):
    """Data lines of associations.txt, split into fields (comment and blank lines skipped)."""
    with open(root / "associations.txt") as f:
        return [line.split() for line in f if line.strip() and not line.startswith("#")]


def ladder_scale(model, precision, seq, column):
    """A scale from the ladder's CSV for this room: column = held_out_scale or room_scale."""
    tag = model if precision == "fp32" else f"{model}_{precision}"
    path = config.OUTPUT_ROOT / "depth_ladder" / tag / "ladder_absrel.csv"
    if not path.exists():
        raise SystemExit(f"No ladder for {tag}: run depth_ladder.py --model {model} --precision {precision} first.")
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["seq"] == seq:
                return float(r[column])
    raise SystemExit(f"{path} has no row for {seq}: rerun depth_ladder.py with {seq} in --seqs.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default=config.DEFAULT_SEQ, choices=config.SEQUENCES)
    parser.add_argument("--depth", default="gt", choices=["gt"] + METRIC_MODELS,
                        help="gt = sensor depth; otherwise a metric model's cached predictions")
    parser.add_argument("--scale", default="heldout", choices=["heldout", "room", "frame", "raw"],
                        help="how model depth is scaled (ignored for gt): heldout = mean of the OTHER rooms' scales "
                             "(what you could ship); room = this room's mean scale (needs this room's GT: a stand-in "
                             "for one good calibration per room); frame = each frame's own AbsRel-optimal scale vs "
                             "sensor depth (oracle: a stand-in for a perfect per-frame scale source like VIO); "
                             "raw = scale 1.0")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16"],
                        help="which cache of the model to read (ignored for gt)")
    parser.add_argument("--every", type=int, default=10,
                        help="fuse every Nth frame (10 matches the prediction caches)")
    parser.add_argument("--kf-dist", type=float, default=None,
                        help="motion keyframes: keep a frame once the camera has moved this many meters "
                             "since the last kept frame (replaces --every)")
    parser.add_argument("--kf-angle", type=float, default=None,
                        help="motion keyframes: ... or turned this many degrees (use with or without --kf-dist)")
    parser.add_argument("--pixels", default="valid", choices=["valid", "all"],
                        help="valid = only pixels where the sensor has a reading (same pixels as gt); "
                             "all = every predicted pixel (the map a robot without a sensor would build)")
    parser.add_argument("--max-depth", type=float, default=3.5,
                        help="only fuse pixels closer than this many meters (sensor noise grows ~ with distance squared, "
                             "so far surfaces become a thick noisy shell); 0 = no limit")
    parser.add_argument("--voxel", type=float, default=0.0125, help="voxel size in meters")
    parser.add_argument("--edge-filter", type=float, default=0,
                        help="drop pixels whose surface is steeper than this many degrees from facing the camera "
                             "(e.g. 75). Removes the smooth 'ramps' a depth model draws across object edges "
                             "(flying pixels); 0 = off")
    parser.add_argument("--fusion", default="points", choices=["points", "tsdf"],
                        help="points = stack every keyframe's points (each frame's error stays in the map); "
                             "tsdf = average surfaces across frames in a truncated signed distance volume, "
                             "then extract one surface (errors that differ between frames average out)")
    parser.add_argument("--sdf-trunc", type=float, default=0.05,
                        help="tsdf only: how far (m) in front of and behind each measured surface a frame votes. "
                             "Larger averages over bigger depth disagreements but blurs thin objects")
    parser.add_argument("--chunk", type=int, default=50,
                        help="downsample every this many frames to bound memory (the voxel grid is the same)")
    parser.add_argument("--no-view", action="store_true", help="save the .ply without opening a viewer")
    args = parser.parse_args()

    root = config.seq_dir(args.seq)
    K = config.intrinsics(args.seq)
    all_rows = read_rows(root)
    if args.kf_dist is not None or args.kf_angle is not None:
        rows = motion_keyframes(all_rows, args.kf_dist, args.kf_angle)
        print(f"Motion keyframes (move >= {args.kf_dist} m or turn >= {args.kf_angle} deg): "
              f"{len(rows)} of {len(all_rows)} frames")
    else:
        rows = all_rows[::args.every]
    report_motion(rows)

    model, scale = None, 1.0
    if args.depth != "gt":
        model = MODELS[args.depth](args.seq, args.precision)
        if args.scale == "heldout":
            scale = ladder_scale(args.depth, args.precision, args.seq, "held_out_scale")
        elif args.scale == "room":
            scale = ladder_scale(args.depth, args.precision, args.seq, "room_scale")
        print(f"{args.depth} ({args.precision}), scale: {args.scale}"
              + ("" if args.scale == "frame" else f" = {scale:.4f}"))
    frame_scales = []

    start_time = time.perf_counter()
    # Downsample in chunks so even --every 1 (hundreds of frames, ~230k points each) fits in memory.
    color, pos, parts, n_raw, volume, n_edge = [], [], [], 0, None, 0
    for k, row in enumerate(rows, 1):
        sensor = np.array(Image.open(root / row[1])) / config.DEPTH_SCALE
        if model is None:
            depth = sensor
        else:
            pred = model.predict({"rgb_file": row[3]})   # cached, so normally just a file read
            if args.scale == "frame":
                ok = (sensor > 0) & (pred > 0)
                scale = fit_scale(sensor[ok], pred[ok], "absrel")
                frame_scales.append(scale)
            depth = pred * scale
        mask = depth > 0
        if args.pixels == "valid":
            mask &= sensor > 0
        if args.max_depth > 0:
            mask &= depth < args.max_depth
        if args.edge_filter > 0:
            keep = facing_mask(depth, K, args.edge_filter)
            n_edge += int((mask & ~keep).sum())
            mask &= keep
        if args.fusion == "tsdf":
            if volume is None:
                volume = TSDF(voxel=args.voxel, trunc=args.sdf_trunc)
            position, rot = pose(row)
            rgb = np.array(Image.open(root / row[3]))[..., :3]
            volume.integrate(depth, mask, rgb, K, rot.as_matrix(), position)
            n_raw += int(mask.sum())
        else:
            c, p = backprop(row, root, K, depth, mask)
            color.append(c)
            pos.append(p)
            n_raw += len(p)
            if len(pos) == args.chunk or k == len(rows):
                parts.append(to_pcd(np.concatenate(pos), np.concatenate(color)).voxel_down_sample(args.voxel))
                color, pos = [], []
        print(f"\r[{k}/{len(rows)}]", end="")
    print()
    if args.fusion == "tsdf":
        pts, cols = volume.extract()                     # points on the averaged surface
        downsampled_pcd = to_pcd(pts, cols)
    else:
        pcd = o3d.geometry.PointCloud()
        for part in parts:
            pcd += part
        downsampled_pcd = pcd.voxel_down_sample(voxel_size=args.voxel)
    time_elapsed = time.perf_counter() - start_time
    if frame_scales:
        fs = np.array(frame_scales)
        print(f"Per-frame scales: mean {fs.mean():.4f}, SD {fs.std():.4f}, range {fs.min():.3f}-{fs.max():.3f}")
    if args.edge_filter > 0:
        print(f"Edge filter ({args.edge_filter:g} deg) dropped {n_edge:,} pixels")
    print(f"Fused {len(rows)} frames in {time_elapsed:.2f} s (includes loading images and depth)")
    print(f"Original points: {n_raw} -> Downsampled points: {len(downsampled_pcd.points)}")

    if args.kf_dist is not None or args.kf_angle is not None:
        name = f"{args.seq}_{args.depth}_kf{args.kf_dist or 0:g}m{args.kf_angle or 0:g}deg"
    else:
        name = f"{args.seq}_{args.depth}_every{args.every}"
    if args.max_depth > 0:
        name += f"_max{args.max_depth:g}m"
    if args.depth != "gt" and args.scale != "heldout":
        name += f"_scale-{args.scale}"
    if args.depth != "gt" and args.precision != "fp32":
        name += f"_{args.precision}"
    if args.depth != "gt" and args.pixels == "all":
        name += "_all"
    if args.edge_filter > 0:
        name += f"_edge{args.edge_filter:g}"
    if args.fusion == "tsdf":
        name += f"_tsdf{100 * args.sdf_trunc:g}cm"
    out = config.maps_dir(args.seq) / f"{name}.ply"
    out.parent.mkdir(parents=True, exist_ok=True)
    success = o3d.io.write_point_cloud(str(out), downsampled_pcd, write_ascii=False, compressed=False)
    print(f"Saved {out}" if success else "Failed to save point cloud.")

    if not args.no_view:
        o3d.visualization.draw_geometries([downsampled_pcd])


def pose(row):
    """(position, Rotation) of one associations row; quaternion is scalar-last."""
    return np.array([float(v) for v in row[5:8]]), R.from_quat([float(v) for v in row[8:12]])


def step(a, b):
    """Translation (m) and rotation (degrees) between two rows' camera poses."""
    pa, ra = pose(a)
    pb, rb = pose(b)
    return float(np.linalg.norm(pb - pa)), float(np.degrees((ra.inv() * rb).magnitude()))


def motion_keyframes(rows, dist, angle):
    """Keep the first frame, then each frame that has moved >= dist m OR turned >= angle degrees
    since the last kept frame (a threshold left as None is ignored)."""
    kept = [rows[0]]
    for r in rows[1:]:
        d, a = step(kept[-1], r)
        if (dist is not None and d >= dist) or (angle is not None and a >= angle):
            kept.append(r)
    return kept


def report_motion(rows):
    """How far and how much the camera moved between consecutive kept frames (median / p90 / max)."""
    if len(rows) < 2:
        return
    steps = np.array([step(a, b) for a, b in zip(rows, rows[1:])])
    d, a = steps[:, 0], steps[:, 1]
    print(f"Motion between kept frames: move median {np.median(d):.3f} / p90 {np.percentile(d, 90):.3f} / "
          f"max {d.max():.3f} m; turn median {np.median(a):.1f} / p90 {np.percentile(a, 90):.1f} / max {a.max():.1f} deg")


def facing_mask(depth, K, max_angle):
    """True where the surface faces the camera within max_angle degrees.
    Each pixel's normal comes from its back-projected neighbours; the angle is between that normal and
    the camera ray. A real surface seen head-on is near 0 deg; the fake ramp a depth model draws across
    an object's edge changes depth by centimetres per pixel, so it is nearly parallel to the ray (75-90 deg).
    Pixels next to missing depth get no normal and are dropped too."""
    fx, fy, cx, cy = K
    z = np.where(depth > 0, depth, np.nan)
    v, u = np.indices(z.shape)
    P = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1)
    dPv, dPu = np.gradient(P, axis=(0, 1))
    n = np.cross(dPu, dPv)
    cos = np.abs(np.sum(n * P, axis=-1)) / (np.linalg.norm(n, axis=-1) * np.linalg.norm(P, axis=-1))
    with np.errstate(invalid="ignore"):
        return cos >= np.cos(np.radians(max_angle))          # NaN (no neighbours) compares False


def to_pcd(points, colors):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
    return pcd


def backprop(imgdata, root, K, depth, mask):
    """imgdata: one associations row (depth_ts depth_file rgb_ts rgb_file pose_ts tx ty tz qx qy qz qw).
    depth: HxW depth in meters. mask: HxW bool, which pixels to keep."""
    arr = np.array(Image.open(root / imgdata[3]))
    position = [float(imgdata[5]), float(imgdata[6]), float(imgdata[7])]
    quat = [float(imgdata[8]), float(imgdata[9]), float(imgdata[10]), float(imgdata[11])]   # scalar-last
    fx, fy, cx, cy = K
    rot = R.from_quat(quat)

    height, width = depth.shape
    indices = np.indices((height, width))
    zmat = depth
    x1mat = zmat * (indices[1] - cx) / fx
    y1mat = zmat * (indices[0] - cy) / fy
    pts_cam = np.stack([x1mat, y1mat, zmat], axis=-1)[mask]
    pts_world = rot.apply(pts_cam) + position
    colors = (arr / 255.0)[mask]
    return colors, pts_world


if __name__ == "__main__":
    main()
