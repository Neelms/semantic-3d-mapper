"""Scale ladder for one metric depth model, from cached predictions only.

For every sequence in config.SEQUENCES it takes every Nth frame (default 10, matching the
cache you built with `cache_predictions.py --every 10`) and computes four rows:

  raw        : each frame's raw value just straight up evaluated against ground truth
  per-frame  : each frame's own fitted scale (oracle). --fit picks how:
               absrel (default) is the scale that minimizes AbsRel exactly (a weighted median
               of gt/pred), so this row is the true best case for AbsRel;
               rel minimizes squared relative error; ls minimizes error in meters;
               median is median(gt)/median(pred)
  per-room   : the mean of that room's per-frame scales, applied to every frame of the room
  held-out   : the mean of the OTHER rooms' room means (each room weighted equally)

Gaps between rows:  frame noise = per-room - per-frame,  room bias = held-out - per-room.

No model is run. Frames missing from outputs/<model>_cache/<seq>/ are skipped and counted.

Usage (from the repo root):
    python depth_ladder.py              # every 10th frame of every sequence
    python depth_ladder.py --every 10 --seqs fr1_xyz fr2_desk fr3_long_office_household
    python depth_ladder.py --model dav2_metric_large
Writes outputs/depth_ladder/<model>/ladder_<fit>.csv, per_frame_<fit>.csv and summary_<fit>.txt.
"""
import argparse
import csv
from pathlib import Path
from models import METRIC_MODELS, cache_dir
import numpy as np

import config
from depth_fit_study import read_associations, load_gt


def cache_path(model, seq, row, precision):
    return cache_dir(model, seq, precision) / (Path(row["rgb_file"]).stem + ".npy")


def load_frames(model, seq, every, precision):
    """Valid GT and prediction pixels for every Nth frame that has a cached prediction."""
    frames, missing = [], 0
    for row in read_associations(seq)[::every]:
        path = cache_path(model,seq, row, precision)
        if not path.exists():
            missing += 1
            continue
        gt = load_gt(seq, row)
        pred = np.load(path).astype(np.float32)
        if pred.shape != gt.shape:
            raise SystemExit(f"Shape mismatch in {seq} {row['rgb_file']}: {pred.shape} vs {gt.shape}")
        m = gt > 0
        frames.append((row, gt[m], pred[m]))
    return frames, missing


def fit_scale(g, p, method):
    """One scale per frame.
    absrel : minimizes AbsRel itself exactly, so the per-frame row is the true best case
    rel    : minimizes sum(((s*p - g) / g)^2), relative error squared (close to absrel, not exact)
    ls     : minimizes sum((s*p - g)^2), error in meters, dominated by far pixels
    median : median(g) / median(p), breaks when a frame has two depth ranges
    """
    if method == "absrel":
        # Exact minimizer of AbsRel = mean(|s*p/g - 1|) = mean((p/g) * |s - g/p|):
        # a weighted median of the ratios g/p with weights p/g.
        ratio, w = g / p, p / g
        order = np.argsort(ratio)
        cum = np.cumsum(w[order])
        return float(ratio[order][np.searchsorted(cum, 0.5 * cum[-1])])
    if method == "rel":
        r = p / g
        return float(r.sum() / np.dot(r, r))
    if method == "ls":
        return float(np.dot(g, p) / np.dot(p, p))
    return float(np.median(g) / np.median(p))


def absrel_delta(g, p, s):
    a = s * p
    return float(np.mean(np.abs(a - g) / g)), float(np.mean(np.maximum(a / g, g / a) < 1.25))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="depthpro", choices=METRIC_MODELS, help="which depth model to evaluate")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--fit", default="absrel", choices=["absrel", "rel", "ls", "median"],
                    help="how each frame's scale is fitted (default: absrel = the scale that minimizes AbsRel)")
    ap.add_argument("--seqs", nargs="+", default=list(config.SEQUENCES), choices=list(config.SEQUENCES))
    args = ap.parse_args()
    if len(args.seqs) < 2:
        raise SystemExit("The held-out row needs at least two sequences.")

    # ---- pass 1: per-frame scales and room means
    data, room_mean, room_sd = {}, {}, {}
    for seq in args.seqs:
        frames, missing = load_frames(args.model, seq, args.every, args.precision)
        if not frames:
            raise SystemExit(f"No cached predictions for {args.model} and {seq}. Run cache_predictions.py --model {args.model} --seq {seq} --every {args.every} first.")
        scales = np.array([fit_scale(g, p, args.fit) for _, g, p in frames])
        data[seq] = (frames, scales, missing)
        room_mean[seq], room_sd[seq] = scales.mean(), scales.std()
        print(f"{seq}: {len(frames)} frames ({missing} missing from cache), "
              f"{args.fit} scale {room_mean[seq]:.3f} +/- {room_sd[seq]:.3f}")

    held_out = {seq: np.mean([room_mean[o] for o in args.seqs if o != seq]) for seq in args.seqs}

    # ---- pass 2: AbsRel and delta for each row of the ladder
    tag = args.model if args.precision == "fp32" else f"{args.model}_{args.precision}"
    out = config.OUTPUT_ROOT / Path("depth_ladder") / tag
    out.mkdir(parents=True, exist_ok=True)
    ladder, per_frame = [], []
    for seq in args.seqs:
        frames, scales, missing = data[seq]
        rows = {"raw": [],"per_frame": [], "per_room": [], "held_out": []}
        for (row, g, p), s in zip(frames, scales):
            r = {"seq": seq, "rgb_file": row["rgb_file"], "depth_ts": row["depth_ts"], f"{args.fit}_scale": s}
            for name, scale in [("raw",1),("per_frame", s), ("per_room", room_mean[seq]), ("held_out", held_out[seq])]:
                ab, de = absrel_delta(g, p, scale)
                rows[name].append((ab, de))
                r[f"{name}_absrel"], r[f"{name}_delta"] = ab, de
            per_frame.append(r)
        res = {k: np.array(v) for k, v in rows.items()}
        ladder.append(dict(
            seq=seq, frames=len(frames), missing=missing,
            room_scale=room_mean[seq], room_scale_sd=room_sd[seq], held_out_scale=held_out[seq],
            **{f"{k}_absrel": res[k][:, 0].mean() for k in res},
            **{f"{k}_delta": res[k][:, 1].mean() for k in res},
            **{f"{k}_absrel_worst": res[k][:, 0].max() for k in res},
        ))

    with open(out / f"ladder_{args.fit}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ladder[0].keys())); w.writeheader(); w.writerows(ladder)
    with open(out / f"per_frame_{args.fit}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0].keys())); w.writeheader(); w.writerows(per_frame)

    # ---- summary
    fit_name = {"absrel": "AbsRel-optimal", "rel": "relative least-squares",
                "ls": "least-squares (meters)", "median": "median-ratio"}[args.fit]
    L = [f"{args.model} scale ladder, {fit_name} scale, every {args.every}th frame", "",
         f"{'sequence':<28}{'frames':>7}{'room s':>14}{'held-out s':>11}",
         ]
    for r in ladder:
        L.append(f"{r['seq']:<28}{r['frames']:>7}{r['room_scale']:>8.3f} +/-{r['room_scale_sd']:.3f}"
                 f"{r['held_out_scale']:>11.3f}")
    cols = ["raw", "per_frame", "per_room", "held_out"]
    head = "".join(f"{c.replace('_', '-'):>10}" for c in cols)
    L += ["", f"{'AbsRel':<28}{head}{'frame noise':>13}{'room bias':>11}"]
    for r in ladder:
        a, b, c = r["per_frame_absrel"], r["per_room_absrel"], r["held_out_absrel"]
        vals = "".join(f"{r[f'{k}_absrel']:>10.4f}" for k in cols)
        L.append(f"{r['seq']:<28}{vals}{b - a:>+13.4f}{c - b:>+11.4f}")
    L += ["", f"{'delta<1.25':<28}{head}"]
    for r in ladder:
        L.append(f"{r['seq']:<28}" + "".join(f"{r[f'{k}_delta']:>10.3f}" for k in cols))
    L += ["", f"{'worst-frame AbsRel':<28}{head}"]
    for r in ladder:
        L.append(f"{r['seq']:<28}" + "".join(f"{r[f'{k}_absrel_worst']:>10.4f}" for k in cols))
    summary = "\n".join(L)
    print("\n" + summary)
    (out / f"summary_{args.fit}.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"\nWrote ladder_{args.fit}.csv, per_frame_{args.fit}.csv and summary_{args.fit}.txt to {out}")


if __name__ == "__main__":
    main()
