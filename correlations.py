"""
associate.py - match TUM RGB-D depth frames to their nearest RGB image and ground-truth pose.

Design:
- Depth is the anchor. Geometry comes from depth + pose, so every depth frame is used
  exactly once and its pose is looked up at the DEPTH timestamp. Color and semantics
  (from RGB) are attached to that geometry.
- Reuse is allowed: two depth frames may share the same RGB image or pose.
- A depth frame is dropped if its nearest RGB image or pose is more than --max-dt seconds away.

Usage (run from anywhere):
    python associate.py path/to/rgbd_dataset_freiburg1_xyz
    python associate.py path/to/dataset --max-dt 0.02 --out associations.txt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config


def load_tum_file(path, names):
    """Read a TUM text file: '#' lines are comments, fields are space-separated.

    Everything is read as text so timestamps can be written back out exactly as they
    appear in the source files. A float copy in column 't' is used for matching.
    """
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=names, dtype=str)
    df["t"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["t"]).reset_index(drop=True)
    return df.sort_values("t", ignore_index=True)


def nearest(sorted_times, query_times):
    """For each query time, return the index of the nearest sorted time and the gap (s)."""
    i = np.searchsorted(sorted_times, query_times)   # sorted[i-1] < query <= sorted[i]
    last = len(sorted_times) - 1
    before = np.clip(i - 1, 0, last)                 # clip handles queries past either end
    after = np.clip(i, 0, last)
    gap_before = np.abs(query_times - sorted_times[before])
    gap_after = np.abs(sorted_times[after] - query_times)
    idx = np.where(gap_before <= gap_after, before, after)
    return idx, np.minimum(gap_before, gap_after)


def associate(dataset_dir, max_dt=0.02):
    """Return one row per kept depth frame, plus the gap arrays and drop mask for reporting."""
    root = Path(dataset_dir)
    depth = load_tum_file(root / "depth.txt", ["timestamp", "filename"])
    rgb = load_tum_file(root / "rgb.txt", ["timestamp", "filename"])
    gt = load_tum_file(root / "groundtruth.txt",
                       ["timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"])

    depth_t = depth["t"].to_numpy()
    pose_idx, pose_gap = nearest(gt["t"].to_numpy(), depth_t)
    rgb_idx, rgb_gap = nearest(rgb["t"].to_numpy(), depth_t)

    keep = (pose_gap <= max_dt) & (rgb_gap <= max_dt)

    matched = pd.DataFrame({
        "depth_timestamp": depth["timestamp"].to_numpy(),
        "depth_file": depth["filename"].to_numpy(),
        "rgb_timestamp": rgb["timestamp"].to_numpy()[rgb_idx],
        "rgb_file": rgb["filename"].to_numpy()[rgb_idx],
        "pose_timestamp": gt["timestamp"].to_numpy()[pose_idx],
        **{c: gt[c].to_numpy()[pose_idx] for c in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]},
    })[keep].reset_index(drop=True)

    return matched, rgb_gap, pose_gap, keep


def report(rgb_gap, pose_gap, keep, max_dt):
    n, kept = len(keep), int(keep.sum())
    print(f"Depth frames: {n}   kept: {kept}   dropped: {n - kept}")
    if n - kept:
        print(f"  dropped because no rgb within {max_dt} s:  {int((rgb_gap > max_dt).sum())}")
        print(f"  dropped because no pose within {max_dt} s: {int((pose_gap > max_dt).sum())}")
    for name, gap in [("depth -> rgb ", rgb_gap), ("depth -> pose", pose_gap)]:
        g = gap[keep] * 1000  # ms, kept frames only
        if len(g):
            print(f"{name}  max gap {g.max():6.2f} ms   mean gap {g.mean():6.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_dir", nargs="?", default=None,
                        help="dataset folder (default: the --seq folder from config.py)")
    parser.add_argument("--seq", default=config.DEFAULT_SEQ, choices=config.SEQUENCES)
    parser.add_argument("--max-dt", type=float, default=0.02,
                        help="max allowed time gap in seconds (default 0.02)")
    parser.add_argument("--out", default="associations.txt")
    args = parser.parse_args()
    if args.dataset_dir is None:
        args.dataset_dir = config.seq_dir(args.seq)

    matched, rgb_gap, pose_gap, keep = associate(args.dataset_dir, args.max_dt)

    out_path = Path(args.dataset_dir) / args.out
    with open(out_path, "w",newline="") as f:
        f.write("# Depth-anchored associations. Pose looked up at the depth timestamp.\n")
        f.write(f"# max_dt = {args.max_dt} s, reuse of rgb/pose allowed\n")
        f.write("# depth_timestamp depth_file rgb_timestamp rgb_file "
                "pose_timestamp tx ty tz qx qy qz qw   (quaternion is scalar-last)\n")
        matched.to_csv(f, sep=" ", header=False, index=False)

    print(f"Wrote {len(matched)} rows to {out_path}")
    report(rgb_gap, pose_gap, keep, args.max_dt)


if __name__ == "__main__":
    main()