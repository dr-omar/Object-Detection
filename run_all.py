#!/usr/bin/env python3
"""Run the whole benchmark sequence in the correct order.

This is the entry point. It runs the four stages with the right flags and stops
on the first failure so you don't discover a broken stack after six GPU hours.

    python run_all.py --smoke        # ~2 min: does anything work at all?
    python run_all.py                # full run
    python run_all.py --dry-run      # print the commands, execute nothing

Stages
------
    1. accuracy   COCO val2017, saving detections for stage 4
    2. latency    three independent repeats, separate processes
    3. report     tables + Pareto figure
    4. crowding   accuracy stratified by scene density

Resume a partial run with --skip: `--skip accuracy` reuses existing results.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

STAGES = ("accuracy", "latency", "report", "crowding")


def run(cmd: list[str], dry_run: bool) -> None:
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    if dry_run:
        return
    start = time.time()
    result = subprocess.run([sys.executable] + cmd[1:] if cmd[0] == "python" else cmd)
    if result.returncode != 0:
        raise SystemExit(
            f"\nFAILED after {time.time() - start:.0f}s: {printable}\n"
            f"Fix this before continuing; later stages depend on it."
        )
    print(f"  done in {time.time() - start:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all")
    ap.add_argument("--smoke", action="store_true",
                    help="50 images, 20 iterations, 1 repeat: verifies the "
                         "stack works without spending GPU hours")
    ap.add_argument("--repeats", type=int, default=3,
                    help="independent latency runs; 3 is the minimum for a CI")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32", "amp"])
    ap.add_argument("--image-size", type=int, default=640)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--coco-root", default="data/coco/val2017")
    ap.add_argument("--ann-file",
                    default="data/coco/annotations/instances_val2017.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--assets", default="paper_assets")
    ap.add_argument("--lock-clocks", action="store_true",
                    help="pin GPU clocks (needs elevated privileges)")
    ap.add_argument("--skip", nargs="*", default=[], choices=STAGES,
                    help="skip stages whose results already exist")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).parent
    if not Path(args.ann_file).exists() and not args.dry_run:
        raise SystemExit(
            f"annotation file not found: {args.ann_file}\n"
            "Download COCO val2017 first (see README).")

    repeats = 1 if args.smoke else args.repeats
    iters = 20 if args.smoke else 1000
    warmup = 5 if args.smoke else 50
    soak = 0 if args.smoke else 60

    print("=" * 62)
    print(f"models={args.models}  repeats={repeats}  iters={iters}  "
          f"batch={args.batch_size}  {args.precision}")
    if args.smoke:
        print("SMOKE MODE: results are not publishable, only a stack check.")
    print("=" * 62)

    # 1. accuracy
    if "accuracy" not in args.skip:
        cmd = ["python", str(here / "run_accuracy.py"),
               "--models", args.models, "--coco-root", args.coco_root,
               "--ann-file", args.ann_file, "--precision", args.precision,
               "--gpu", str(args.gpu), "--out", args.results,
               "--save-detections"]
        if args.smoke:
            cmd += ["--limit", "50"]
        run(cmd, args.dry_run)

    # 2. latency, one process per repeat
    if "latency" not in args.skip:
        for r in range(1, repeats + 1):
            cmd = ["python", str(here / "run_latency.py"),
                   "--models", args.models, "--image-dir", args.coco_root,
                   "--image-size", str(args.image_size),
                   "--batch-size", str(args.batch_size),
                   "--precision", args.precision, "--warmup", str(warmup),
                   "--iters", str(iters), "--gpu", str(args.gpu),
                   "--repeat-id", str(r), "--soak-seconds", str(soak),
                   "--out", args.results]
            if args.lock_clocks:
                cmd.append("--lock-clocks")
            run(cmd, args.dry_run)

    # 3. tables and figure
    if "report" not in args.skip:
        run(["python", str(here / "make_report.py"),
             "--results", args.results, "--out", args.assets,
             "--config", f"bs{args.batch_size}_{args.precision}"], args.dry_run)

    # 4. crowding analysis
    if "crowding" not in args.skip:
        run(["python", str(here / "analyze_crowding.py"),
             "--results", args.results, "--ann-file", args.ann_file,
             "--out", args.assets], args.dry_run)

    if args.dry_run:
        return

    print("\n" + "=" * 62)
    print(f"Tables and figure written to {args.assets}/")
    print("  table_accuracy.tex, table_latency.tex  -> paste into the paper")
    print("  pareto.pdf                             -> Figure 5")
    print("  crowding.md                            -> the crowding result")
    if args.smoke:
        print("\nSmoke run only. Re-run without --smoke for real numbers.")
    else:
        print("\nBefore writing any 'X is faster than Y' claim, check separation:")
        print(f"  python make_report.py --results {args.results} "
              f"--out {args.assets} --compare MODEL_A MODEL_B")
    print("=" * 62)


if __name__ == "__main__":
    main()
