#!/usr/bin/env python3
"""COCO val2017 accuracy evaluation.

Examples
--------
    # smoke test on 50 images first; confirm unmapped_labels is empty
    python run_accuracy.py --models rtdetr-r50 --limit 50

    # full evaluation, native preprocessing (reproduces published numbers)
    python run_accuracy.py --models all

    # full evaluation at the same fixed input used for latency
    python run_accuracy.py --models all --image-size 640
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench import accuracy, env, registry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all")
    ap.add_argument("--coco-root", default="data/coco/val2017")
    ap.add_argument("--ann-file",
                    default="data/coco/annotations/instances_val2017.json")
    ap.add_argument("--limit", type=int, default=None,
                    help="evaluate only the first N images (smoke testing)")
    ap.add_argument("--image-size", type=int, default=None,
                    help="force a fixed square input to match latency conditions; "
                         "omit for each model's native preprocessing")
    ap.add_argument("--threshold", type=float, default=0.001,
                    help="keep low: COCO AP rewards low-confidence detections")
    ap.add_argument("--max-dets", type=int, default=100,
                    help="detections kept per image; COCO AP caps at 100, but "
                         "raising it diagnoses truncation losses")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32", "amp"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--allow-unmapped", action="store_true",
                    help="write results even when class names fail to map. "
                         "Only for debugging: unmapped classes are discarded "
                         "outright, so the AP is understated, not merely noisy")
    ap.add_argument("--save-detections", action="store_true",
                    help="persist raw detections so analyze_crowding.py can "
                         "re-score them without re-running inference")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env.write(env.capture(args.gpu), out_dir / "environment.json")

    keys = registry.available() if args.models == "all" else args.models.split(",")

    for key in keys:
        print(f"\n=== {key} ===")
        try:
            adapter = registry.build(key, dtype=args.precision)
            adapter.load()
        except NotImplementedError as exc:
            print(f"  SKIP: {exc}")
            continue
        except Exception as exc:
            print(f"  FAILED to load: {type(exc).__name__}: {exc}")
            continue

        result = accuracy.evaluate(
            adapter, args.coco_root, args.ann_file,
            limit=args.limit, threshold=args.threshold,
            max_dets=args.max_dets,
            image_size=args.image_size,
            return_detections=args.save_detections,
        )

        if result["unmapped_labels"]:
            n_bad = len(result["unmapped_labels"])
            msg = (f"  {n_bad} class name(s) did not map to a COCO category: "
                   f"{result['unmapped_labels']}\n"
                   f"  Every detection in those classes was discarded, so this "
                   f"AP is understated by roughly {100.0 * n_bad / 80:.0f}% of "
                   f"the class space -- typically several AP points.\n"
                   f"  Add the spellings to ALIASES in bench/accuracy.py.")
            if not args.allow_unmapped:
                print(f"\n  REFUSING TO WRITE RESULT\n{msg}")
                continue
            print(f"  WARNING (result written anyway)\n{msg}")
            record_invalid = True
        else:
            record_invalid = False

        record = {
            "model": key,
            "label": registry.REGISTRY[key].label,
            "precision": args.precision,
            "accuracy": result,
            "invalid_unmapped_labels": record_invalid,
        }
        suffix = f"__size{args.image_size}" if args.image_size else "__native"
        suffix += f"__{args.precision}"
        if args.max_dets != 100:
            suffix += f"__d{args.max_dets}"
        if args.limit:
            suffix += f"__n{args.limit}"
        path = out_dir / f"{key}__accuracy{suffix}.json"
        path.write_text(json.dumps(record, indent=2))

        m = result["metrics"]
        print(f"  AP {100*m['AP']:.1f} | AP50 {100*m['AP50']:.1f} | "
              f"APS {100*m['APS']:.1f} | APM {100*m['APM']:.1f} | "
              f"APL {100*m['APL']:.1f}")
        print(f"  wrote {path}")

        del adapter
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
