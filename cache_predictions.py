"""Runs a depth model on a sequence (every Nth frame, plus an optional window) and caches the raw
output in outputs/<model name>_cache/<seq>/. Frames already in the cache are skipped, so it only
ever adds to the cache. Raw model output never needs recomputing unless the data changes.

--benchmark 1 times the model instead of caching:
  timed step = loaded image -> depth map in CPU memory (disk reads are outside the timer)
  per-frame times are appended to outputs/timing/<model>_<seq>.csv (warm-up frames included, flagged)
  one summary line per run (median, fps, p90 over the non-warm-up frames) goes to outputs/timing/summary.csv
"""
import argparse
import csv
import time
from datetime import datetime

import numpy as np
import torch

import config
from depth_fit_study import read_associations, pick_frames
from models import MODELS




def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def append_csv(path, header, rows):
    """Append rows to a CSV, writing the header only if the file is new/empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(header)
        w.writerows(rows)


def benchmark(model, rows, warmup, notes):
    model.ensure_loaded()                    # model loading is never timed
    times = []
    for k, row in enumerate(rows):
        image = model.load_image(row)        # disk read, not timed
        sync()
        start = time.perf_counter()
        model.infer(image)                   # returns a numpy array, so the GPU work is finished
        sync()
        times.append((time.perf_counter() - start) * 1000)
        tag = " (warm-up)" if k < warmup else ""
        print(f"[{k + 1}/{len(rows)}] {row['rgb_file']}  {times[-1]:.1f} ms{tag}")

    run = datetime.now().isoformat(timespec="seconds")
    timing = config.OUTPUT_ROOT / "timing"
    append_csv(timing / f"{model.name}_{model.seq}.csv",
               ["run", "model", "seq", "rgb_file", "frame_index", "ms", "warmup", "notes"],
               [[run, model.name, model.seq, row["rgb_file"], k, f"{ms:.2f}", int(k < warmup), notes]
                for k, (row, ms) in enumerate(zip(rows, times))])

    t = np.array(times[warmup:])
    median, p90 = np.median(t), np.percentile(t, 90)
    append_csv(timing / "summary.csv",
               ["run", "model", "seq", "frames", "warmup", "median_ms", "fps", "p90_ms", "gpu", "notes"],
               [[run, model.name, model.seq, len(t), warmup, f"{median:.2f}", f"{1000 / median:.2f}",
                 f"{p90:.2f}", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", notes]])
    print(f"\n{model.name} on {model.seq}: median {median:.1f} ms ({1000 / median:.1f} fps), "
          f"p90 {p90:.1f} ms over {len(t)} frames ({warmup} warm-up dropped)")
    print(f"Appended to {timing / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dav2_small", choices=MODELS, help="which depth model to run")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"], 
                    help="fp16 runs in half precision and caches to <model>_fp16_cache")
    ap.add_argument("--seq", default=config.DEFAULT_SEQ, choices=config.SEQUENCES)
    ap.add_argument("--every", type=int, default=10, help="use every Nth frame")
    ap.add_argument("--window", type=float, nargs=2, metavar=("T0", "T1"),
                    help="also use every frame with depth timestamp in [T0, T1]")
    ap.add_argument("--benchmark", type=int, default=0,
                    help="1 = time the model (nothing is cached), 0 = fill the cache (default)")
    ap.add_argument("--warmup", type=int, default=10, help="benchmark frames left out of the summary")
    ap.add_argument("--notes", default="", help="free text saved with a benchmark run, e.g. 'fp16 test'")
    args = ap.parse_args()

    model = MODELS[args.model](args.seq, args.precision)
    rows = pick_frames(read_associations(args.seq), args.every, args.window)
    if not rows:
        raise SystemExit("No frames selected: check --every / --window.")

    if args.benchmark:
        if len(rows) <= args.warmup:
            raise SystemExit(f"Only {len(rows)} frames but --warmup {args.warmup}: lower --every or --warmup.")
        benchmark(model, rows, args.warmup, args.notes)
        return

    for k, row in enumerate(rows, 1):
        model.predict(row)
        print(f"[{k}/{len(rows)}] {row['rgb_file']}")


if __name__ == "__main__":
    main()
