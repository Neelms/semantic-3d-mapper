"""Does Depth Pro need a scale, or a scale AND a shift, to match TUM ground truth?

For each sampled frame this script:
  1. runs Depth Pro once and caches the depth map (float16 .npy), so reruns are instant
  2. fits four alignments against ground truth, on pixels where GT > 0:
       median   : s = median(gt) / median(pred)            (what depth.py does today)
       ratio    : s = median(gt / pred)                     (per-pixel ratio, robust to two-hump scenes)
       ls_scale : s minimizing sum (gt - s*pred)^2          (least squares, scale only)
       ls_affine: s, t minimizing sum (gt - (s*pred + t))^2 (least squares, scale + shift in meters)
  3. reports AbsRel and delta<1.25 for each, plus the fitted shift
  4. saves a per-frame CSV and, for the calmest and worst frames, a GT-vs-pred scatter
     with the fitted lines and a GT depth histogram

Usage (from the repo root):
    python depth_fit_study.py --seq fr2_desk --every 25
    python depth_fit_study.py --seq fr2_desk --window 1311868183 1311868190   # every frame in a time window
    python depth_fit_study.py --seq fr2_desk --every 25 --window 1311868183 1311868190   # both
    python depth_fit_study.py --seq fr2_desk --scatter rgb/1311868184.968436.png      # force a scatter frame

Outputs go to outputs/depth_fit/<seq>/ ; cached Depth Pro maps to outputs/depthpro_cache/<seq>/.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import config
from models import MODELS

METHODS = ["median", "ratio", "ls_scale", "ls_affine"]


# ---------------------------------------------------------------- data ---------

def read_associations(seq):
    """Rows of associations.txt as dicts (header/comment lines skipped)."""
    rows = []
    with open(config.seq_dir(seq) / "associations.txt") as f:
        for line in f:
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            rows.append(dict(depth_ts=float(p[0]), depth_file=p[1],
                             rgb_ts=float(p[2]), rgb_file=p[3]))
    return rows


def pick_frames(rows, every, window):
    """Every Nth row, plus every row inside the [t0, t1] window (by depth timestamp)."""
    keep = set()
    if every:
        keep.update(range(0, len(rows), every))
    if window:
        t0, t1 = window
        keep.update(i for i, r in enumerate(rows) if t0 <= r["depth_ts"] <= t1)
    return [rows[i] for i in sorted(keep)]


def load_gt(seq, row):
    return np.array(Image.open(config.seq_dir(seq) / row["depth_file"])) / config.DEPTH_SCALE


# ---------------------------------------------------------------- fitting ------

def fit_all(gt, pred):
    """Fit every alignment on valid pixels. Returns {method: (scale, shift)}."""
    g, p = gt, pred
    fits = {
        "median": (np.median(g) / np.median(p), 0.0),
        "ratio": (np.median(g / p), 0.0),
        "ls_scale": (np.dot(g, p) / np.dot(p, p), 0.0),
    }
    A = np.column_stack([p, np.ones_like(p)])
    s, t = np.linalg.lstsq(A, g, rcond=None)[0]
    fits["ls_affine"] = (s, t)
    return fits


def metrics(gt, aligned):
    """AbsRel and delta<1.25 over pixels where the aligned prediction is positive."""
    ok = aligned > 0
    g, a = gt[ok], aligned[ok]
    absrel = np.mean(np.abs(a - g) / g)
    delta = np.mean(np.maximum(a / g, g / a) < 1.25)
    return absrel, delta, 1.0 - ok.mean()   # last value: fraction of pixels dropped (<= 0 after shift)


# ---------------------------------------------------------------- plots --------

def scatter_plot(gt, pred, fits, title, out_png, n=6000, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    idx = rng.choice(gt.size, size=min(n, gt.size), replace=False)
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(12, 5))

    ax.scatter(gt[idx], pred[idx], s=2, alpha=0.3, color="0.4", label="pixels (subsample)")
    xs = np.linspace(0, gt.max() * 1.05, 100)
    styles = {"median": ("tab:orange", "--"), "ls_scale": ("tab:blue", "-"), "ls_affine": ("tab:red", "-")}
    for m, (c, ls) in styles.items():
        s, t = fits[m]
        # pred that each fit implies for a given gt: gt = s*pred + t  ->  pred = (gt - t) / s
        ax.plot(xs, (xs - t) / s, color=c, ls=ls,
                label=f"{m}: gt = {s:.3f}·pred {t:+.3f} m")
    ax.plot(xs, xs, color="k", lw=0.8, ls=":", label="pred = gt")
    ax.set_xlabel("ground-truth depth (m)")
    ax.set_ylabel("Depth Pro depth (m)")
    ax.set_xlim(0, xs[-1]); ax.set_ylim(0, max(pred[idx].max(), xs[-1]) * 1.05)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(title, fontsize=10)

    axh.hist(gt, bins=80, color="tab:blue", alpha=0.6, label="ground truth")
    axh.hist(pred * fits["median"][0], bins=80, color="tab:orange", alpha=0.5, label="Depth Pro × median scale")
    axh.axvline(np.median(gt), color="tab:blue", lw=1.5, label="GT median")
    axh.axvline(np.median(pred) * fits["median"][0], color="tab:orange", lw=1.5, ls="--",
                label="pred median (scaled)")
    axh.set_xlabel("depth (m)")
    axh.set_ylabel("pixel count")
    axh.legend(fontsize=8)
    axh.set_title("Depth histogram: one hump or two?", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def timeline_plot(results, seq, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["depth_ts"] for r in results])
    t = t - t[0]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for m, c in zip(["median", "ratio", "ls_scale"], ["tab:orange", "tab:green", "tab:blue"]):
        y = np.array([r[f"{m}_scale"] for r in results])
        a1.plot(t, _break_gaps(t, y), marker=".", ms=3, color=c, label=f"{m} scale")
    a1.set_ylabel("scale factor")
    a1.legend(fontsize=8)
    a1.set_title(f"{seq}: per-frame scale by method (line breaks where frames are > 0.5 s apart)", fontsize=10)
    y = np.array([r["ls_affine_shift"] for r in results])
    a2.plot(t, _break_gaps(t, y), marker=".", ms=3, color="tab:red")
    a2.axhline(0, color="k", lw=0.8)
    a2.set_ylabel("fitted shift t (m)")
    a2.set_xlabel("seconds since first sampled frame")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _break_gaps(t, y, gap=0.5):
    """Insert NaN where consecutive frames are more than `gap` seconds apart, so lines break."""
    y = y.astype(float).copy()
    y[1:][np.diff(t) > gap] = np.nan
    return y


# ---------------------------------------------------------------- main ---------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dav2_small", choices=MODELS, help="which depth model to run")
    ap.add_argument("--seq", default=config.DEFAULT_SEQ, choices=config.SEQUENCES)
    ap.add_argument("--every", type=int, default=25, help="use every Nth frame (0 = none)")
    ap.add_argument("--window", type=float, nargs=2, metavar=("T0", "T1"),
                    help="also use every frame with depth timestamp in [T0, T1]")
    ap.add_argument("--scatter", nargs="*", default=[],
                    help="RGB filenames to always draw a scatter for, e.g. rgb/1311868184.968436.png")
    ap.add_argument("--min-spread", type=float, default=1.5,
                    help="frames count as 'wide' when GT 90th/10th percentile depth >= this")
    args = ap.parse_args()

    rows = pick_frames(read_associations(args.seq), args.every, args.window)
    if not rows:
        raise SystemExit("No frames selected: check --every / --window.")
    out = config.OUTPUT_ROOT / "depth_fit" / args.seq / args.model
    out.mkdir(parents=True, exist_ok=True)  
    
    model = MODELS[args.model](args.seq)

    results = []
    for k, row in enumerate(rows, 1):
        gt_full = load_gt(args.seq, row)
        pred_full = model.predict(row)
        if pred_full.shape != gt_full.shape:
            raise SystemExit(f"Shape mismatch on {row['rgb_file']}: pred {pred_full.shape} vs GT {gt_full.shape}")
        mask = gt_full > 0
        gt, pred = gt_full[mask], pred_full[mask]

        fits = fit_all(gt, pred)
        p10, p90 = np.percentile(gt, [10, 90])
        r = dict(row, rgb_depth_gap_ms=1000 * (row["rgb_ts"] - row["depth_ts"]),
                 valid_frac=mask.mean(), gt_median=np.median(gt), pred_median=np.median(pred),
                 gt_spread=p90 / p10)   # how wide the depth range is; shift is only identifiable if wide
        for m, (s, t) in fits.items():
            absrel, delta, dropped = metrics(gt, s * pred + t)
            r.update({f"{m}_scale": s, f"{m}_shift": t, f"{m}_absrel": absrel,
                      f"{m}_delta": delta, f"{m}_dropped": dropped})
        results.append(r)
        print(f"[{k}/{len(rows)}] {row['rgb_file']}  "
              f"median AbsRel {r['median_absrel']:.3f}  affine AbsRel {r['ls_affine_absrel']:.3f}  "
              f"shift {r['ls_affine_shift']:+.3f} m")

    # ---- per-frame CSV
    csv_path = out / "per_frame.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    # ---- summary
    def col(name):
        return np.array([r[name] for r in results])

    lines = [f"Sequence {args.seq}: {len(results)} frames", "",
             f"{'method':<10} {'AbsRel mean':>11} {'AbsRel worst':>12} {'delta<1.25':>10} {'scale mean±SD':>16}"]
    for m in METHODS:
        a, d, s = col(f"{m}_absrel"), col(f"{m}_delta"), col(f"{m}_scale")
        lines.append(f"{m:<10} {a.mean():>11.4f} {a.max():>12.4f} {d.mean():>10.3f} "
                     f"{s.mean():>9.3f} ± {s.std():.3f}")
    wide = col("gt_spread") >= args.min_spread
    sh, sc = col("ls_affine_shift")[wide], col("ls_affine_scale")[wide]
    gain = col("ls_scale_absrel") - col("ls_affine_absrel")
    lines += ["",
              f"Scale and shift can only be told apart when a frame spans a range of depths.",
              f"Frames with GT p90/p10 >= {args.min_spread}: {wide.sum()} of {len(results)}"]
    if wide.any():
        lines += [f"  On those frames, affine shift t (m): mean {sh.mean():+.3f}, SD {sh.std():.3f}, "
                  f"median {np.median(sh):+.3f}, range {sh.min():+.3f} to {sh.max():+.3f}",
                  f"  affine scale: mean {sc.mean():.3f} ± {sc.std():.3f}",
                  f"  frames with |t| > 0.05 m: {np.mean(np.abs(sh) > 0.05):.0%}",
                  f"  AbsRel gain from adding a shift: mean {gain[wide].mean():.4f}"]
    lines += [f"AbsRel gain from adding a shift, all frames: mean {gain.mean():.4f} "
              f"(flat frames gain little real information from the extra parameter)",
              f"Frames where median scale and per-pixel ratio scale differ by > 10%: "
              f"{np.mean(np.abs(col('median_scale') / col('ratio_scale') - 1) > 0.10):.0%}",
              f"Max pixels dropped by the affine fit (aligned depth <= 0): {col('ls_affine_dropped').max():.2%}"]
    summary = "\n".join(lines)
    print("\n" + summary)
    (out / "summary.txt").write_text(summary + "\n")

    # ---- plots: calmest frame, worst median-scale frame, and any requested ones
    med_abs = col("median_absrel")
    picks = {"calm": int(np.argmin(np.abs(med_abs - np.median(med_abs)))),
             "worst": int(np.argmax(med_abs))}
    for name in args.scatter:
        hit = [i for i, r in enumerate(results) if r["rgb_file"] == name]
        if hit:
            picks[Path(name).stem] = hit[0]
        else:
            print(f"--scatter {name}: not among the sampled frames (add it with --window)")
    for label, i in picks.items():
        row = results[i]
        gt_full = load_gt(args.seq, row)
        pred_full = model.predict(row)
        mask = gt_full > 0
        fits = {m: (row[f"{m}_scale"], row[f"{m}_shift"]) for m in METHODS}
        title = (f"{args.seq} · {row['rgb_file']} ({label}, GT p90/p10 = {row['gt_spread']:.2f})\n"
                 f"AbsRel  median {row['median_absrel']:.3f} · ls_scale {row['ls_scale_absrel']:.3f} · "
                 f"ls_affine {row['ls_affine_absrel']:.3f}")
        scatter_plot(gt_full[mask], pred_full[mask], fits, title, out / f"scatter_{label}.png")
    timeline_plot(results, args.seq, out / "timeline.png")
    print(f"\nWrote {csv_path}, summary.txt, timeline.png and scatter_*.png to {out}")


if __name__ == "__main__":
    main()
