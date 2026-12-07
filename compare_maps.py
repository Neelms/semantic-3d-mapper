"""Compare fused maps against a reference map with the standard reconstruction metrics.

  completeness : for each REFERENCE point, distance to the nearest TEST point.
                 Large distances = parts of the reference the test map is missing.
  accuracy     : for each TEST point, distance to the nearest REFERENCE point.
                 Large distances = points that should not be there (ghost layers, noise).
  ratio @ tau  : share of points within tau of the other map (completeness ratio, accuracy ratio).
  chamfer      : mean of the two mean distances.

Sparser-but-complete maps keep completeness distances around the point spacing (under tau);
a missing object shows up as a cluster of reference points far over tau.

Usage (from the repo root; paths are relative to outputs/ unless absolute):
    python compare_maps.py --ref fr1_xyz_gt_every1.ply --test fr1_xyz_gt_every10.ply fr1_xyz_gt_every20.ply
    python compare_maps.py --ref fr1_xyz_gt_every10.ply --test fr1_xyz_dav2_metric_small_every10_fp16.ply
    python compare_maps.py --ref fr1_xyz_gt_every1.ply --test fr1_xyz_gt_every10.ply fr1_xyz_gt_every40.ply --plot --color
    python compare_maps.py --ref fr1_xyz_gt_every1.ply --test fr1_xyz_gt_kf0.1m10deg.ply --regions --region-limit 0.10
Appends one row per test map to outputs/map_compare.csv. --plot saves the overlaid distance plots and
--color saves colored maps (red = far) to outputs/map_compare/.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import config


def load_points(name):
    import open3d as o3d
    path = Path(name)
    if not path.is_absolute():
        path = config.OUTPUT_ROOT / path
    if not path.exists():
        raise SystemExit(f"Not found: {path}")
    return np.asarray(o3d.io.read_point_cloud(str(path)).points), path.name


def nearest(from_pts, to_pts):
    """Distance from every point of from_pts to its nearest neighbour in to_pts (meters)."""
    return cKDTree(to_pts).query(from_pts, k=1, workers=-1)[0]


def compare(ref, test, taus):
    """Returns (summary dict, completeness distances per ref point, accuracy distances per test point)."""
    comp = nearest(ref, test)    # reference -> test
    acc = nearest(test, ref)     # test -> reference
    out = {"ref_points": len(ref), "test_points": len(test),
           "completeness_mean_cm": 100 * comp.mean(), "completeness_p95_cm": 100 * np.percentile(comp, 95), "completeness_max_cm": 100 * comp.max(),
           "accuracy_mean_cm": 100 * acc.mean(), "accuracy_p95_cm": 100 * np.percentile(acc, 95),
           "chamfer_cm": 50 * (comp.mean() + acc.mean())}
    for t in taus:
        out[f"completeness_ratio_{100 * t:g}cm"] = float((comp < t).mean())
        out[f"accuracy_ratio_{100 * t:g}cm"] = float((acc < t).mean())
    return out, comp, acc


def red_regions(points, dist, tau, link):
    """Group the reference points farther than tau from the test map into regions: two such points are
    in the same region if a chain of them, each within `link` m of the next, connects them.
    Returns a list of (n_points, length_m), largest first; length = longest side of a box turned to fit
    the region (principal axes), so a diagonal strip is not overcounted."""
    red = points[dist > tau]
    if len(red) == 0:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pairs = cKDTree(red).query_pairs(link, output_type="ndarray").reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(red), len(red)))
    _, labels = connected_components(graph, directed=False)
    # Split the points by region once (sorting), instead of scanning all points for every region.
    order = np.argsort(labels, kind="stable")
    cuts = np.flatnonzero(np.diff(labels[order])) + 1
    regions = []
    for pts in np.split(red[order], cuts):
        if len(pts) < 3:
            length = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        else:
            centered = pts - pts.mean(0)
            axes = np.linalg.svd(centered, full_matrices=False)[2]
            proj = centered @ axes.T
            length = float((proj.max(0) - proj.min(0)).max())
        regions.append((len(pts), length))
    return sorted(regions, key=lambda r: -r[1])


def plot_distances(results, ref_name, taus, path):
    """Overlaid completeness distributions (log-count histogram and cumulative curve), one line per test map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    top = max(np.percentile(comp, 99.9) for _, comp, _ in results) * 100
    bins = np.linspace(0, max(top, 100 * max(taus) * 1.5), 120)
    for name, comp, _ in results:
        d = comp * 100
        # Anything past the right edge goes into the last bin, so the far tail is never silently dropped.
        ax1.hist(np.minimum(d, bins[-1] - 1e-6), bins=bins, histtype="step", linewidth=1.4,
                 label=f"{name} (max {d.max():.0f} cm)")
        xs = np.sort(d)
        ax2.plot(xs, np.arange(1, len(xs) + 1) / len(xs), linewidth=1.4, label=name)
    for t in taus:
        for ax in (ax1, ax2):
            ax.axvline(100 * t, color="gray", linestyle=":", linewidth=1)
    ax1.set_yscale("log")
    ax1.legend(fontsize=7, loc="upper right")
    ax1.text(0.99, 0.02, f"last bin = {bins[-1]:.0f} cm or more", transform=ax1.transAxes, ha="right", fontsize=8)
    ax1.set_xlabel("distance from reference point to nearest test point (cm)")
    ax1.set_ylabel("reference points (log scale)")
    ax1.set_title("Completeness distances: a tail to the right = missing surfaces")
    ax2.set_xlim(0, bins[-1])
    ax2.set_xlabel("distance (cm)")
    ax2.set_ylabel("share of reference points within distance")
    ax2.set_title("Cumulative: dotted lines = tau")
    ax2.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"reference: {ref_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_colored(points, dist, vmax, path):
    """Points colored by distance: blue = 0, red = vmax or more."""
    import open3d as o3d
    t = np.clip(dist / vmax, 0, 1)[:, None]
    colors = (1 - t) * np.array([0.15, 0.35, 0.95]) + t * np.array([0.95, 0.1, 0.1])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(path), pcd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference .ply (e.g. sensor depth, every frame)")
    ap.add_argument("--test", nargs="+", required=True, help="one or more .ply maps to compare")
    ap.add_argument("--tau", type=float, nargs="+", default=[0.025, 0.05],
                    help="distance thresholds in meters for the ratios (default 2.5 cm and 5 cm)")
    ap.add_argument("--plot", action="store_true",
                    help="save overlaid completeness histogram + cumulative curve to outputs/map_compare/")
    ap.add_argument("--color", action="store_true",
                    help="save, per test map, the reference colored by completeness distance (where things are "
                         "missing) and the test map colored by accuracy distance (phantom surfaces)")
    ap.add_argument("--color-max", type=float, default=0.10,
                    help="distance in meters shown as full red in the colored maps (default 10 cm)")
    ap.add_argument("--regions", action="store_true",
                    help="group missing reference points (farther than the first --tau) into regions and report "
                         "their sizes; a map fails if any region is longer than --region-limit")
    ap.add_argument("--region-limit", type=float, default=0.10, help="largest allowed missing region, meters")
    ap.add_argument("--region-link", type=float, default=0.025,
                    help="missing points closer than this (m) belong to the same region (default 2 voxels)")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    ref, ref_name = load_points(args.ref)
    run = datetime.now().isoformat(timespec="seconds")
    rows, results = [], []
    extra = config.OUTPUT_ROOT / "map_compare"
    for t in args.test:
        test, test_name = load_points(t)
        summary, comp, acc = compare(ref, test, args.tau)
        if args.regions:
            regs = red_regions(ref, comp, args.tau[0], args.region_link)
            over = [r for r in regs if r[1] > args.region_limit]
            summary.update({"regions": len(regs), "largest_region_cm": 100 * regs[0][1] if regs else 0.0,
                            f"regions_over_{100 * args.region_limit:g}cm": len(over),
                            "region_pass": int(not over)})
            top = ", ".join(f"{100 * l:.0f} cm ({n} pts)" for n, l in regs[:5])
            print(f"{test_name}: {len(regs)} missing regions (> {100 * args.tau[0]:g} cm away), "
                  f"{len(over)} longer than {100 * args.region_limit:g} cm -> {'PASS' if not over else 'FAIL'}; "
                  f"largest: {top}")
        rows.append({"run": run, "ref": ref_name, "test": test_name, **summary, "notes": args.notes})
        results.append((test_name, comp, acc))
        if args.color:
            extra.mkdir(parents=True, exist_ok=True)
            pair = f"{Path(ref_name).stem}__vs__{Path(test_name).stem}"
            save_colored(ref, comp, args.color_max, extra / f"{pair}_completeness.ply")
            save_colored(test, acc, args.color_max, extra / f"{pair}_accuracy.ply")
            print(f"Colored maps: {extra / (pair + '_completeness.ply')} and _accuracy.ply")

    t0 = f"{100 * args.tau[0]:g}cm"
    print(f"reference: {ref_name} ({len(ref):,} points)\n")
    print(f"{'test map':<46}{'points':>10}{'compl mean':>12}{'compl @' + t0:>13}{'acc mean':>10}{'acc @' + t0:>11}{'chamfer':>9}")
    for r in rows:
        print(f"{r['test']:<46}{r['test_points']:>10,}{r['completeness_mean_cm']:>10.2f}cm"
              f"{r[f'completeness_ratio_{t0}']:>12.1%}{r['accuracy_mean_cm']:>8.2f}cm"
              f"{r[f'accuracy_ratio_{t0}']:>11.1%}{r['chamfer_cm']:>7.2f}cm")
    others = [f"{100 * t:g}cm" for t in args.tau[1:]]
    for o in others:
        print(f"\nat {o}: " + "; ".join(f"{r['test']}: compl {r[f'completeness_ratio_{o}']:.1%}, "
                                         f"acc {r[f'accuracy_ratio_{o}']:.1%}" for r in rows))

    # Append to the first CSV whose header matches these columns (different options give different columns).
    header = list(rows[0].keys())
    for path in [config.OUTPUT_ROOT / "map_compare.csv",
                 config.OUTPUT_ROOT / f"map_compare_{'_'.join(f'{100 * t:g}' for t in args.tau)}.csv",
                 config.OUTPUT_ROOT / f"map_compare_{run.replace(':', '')}.csv"]:
        if not path.exists() or path.stat().st_size == 0:
            new = True
            break
        with open(path) as f:
            if f.readline().strip().split(",") == header:
                new = False
                break
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\nAppended to {path}")

    if args.plot:
        extra.mkdir(parents=True, exist_ok=True)
        plot_path = extra / f"{Path(ref_name).stem}__completeness_{run.replace(':', '')}.png"
        plot_distances(results, ref_name, args.tau, plot_path)
        print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()
