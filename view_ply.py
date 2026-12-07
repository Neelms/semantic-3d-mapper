"""Open one or more .ply point clouds in the Open3D viewer.

Usage (from the repo root; names are looked up in outputs/ and outputs/map_compare/ unless absolute):
    python view_ply.py fr1_xyz_gt_every10.ply
    python view_ply.py fr1_xyz_gt_every1__vs__fr1_xyz_gt_every40_completeness.ply
    python view_ply.py fr1_xyz_gt_every10.ply fr1_xyz_dav2_metric_small_every10_fp16.ply   # one window each, in turn
    python view_ply.py a.ply b.ply --together                                              # overlaid in one window
Viewer keys: drag = rotate, scroll = zoom, shift+drag = pan, +/- = point size, Q or Esc = close.
"""
import argparse
from pathlib import Path

import open3d as o3d

import config


def find(name):
    p = Path(name)
    for cand in ([p] if p.is_absolute() else [p, config.OUTPUT_ROOT / p, config.OUTPUT_ROOT / "map_compare" / p]):
        if cand.exists():
            return cand
    raise SystemExit(f"Not found: {name} (looked in the current folder, outputs/ and outputs/map_compare/)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help=".ply files to view")
    ap.add_argument("--together", action="store_true", help="show all files in one window")
    args = ap.parse_args()

    clouds = []
    for f in args.files:
        path = find(f)
        pcd = o3d.io.read_point_cloud(str(path))
        print(f"{path.name}: {len(pcd.points):,} points")
        clouds.append((path.name, pcd))

    if args.together:
        o3d.visualization.draw_geometries([c for _, c in clouds], window_name=" + ".join(n for n, _ in clouds))
    else:
        for name, pcd in clouds:
            o3d.visualization.draw_geometries([pcd], window_name=name)


if __name__ == "__main__":
    main()
