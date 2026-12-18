#!/usr/bin/env python3
"""Latency, memory, and energy benchmark.

Each invocation is one independent repeat. Run it three times as separate
processes and aggregate with make_report.py; repeating inside one process shares
allocator state and autotuner caches and understates true variability.

Examples
--------
    # one model, one configuration
    python run_latency.py --models rtdetr-r50 --batch-size 1 --precision fp16

    # three independent repeats, all hub-available models
    for r in 1 2 3; do
      python run_latency.py --models all --repeat-id $r --out results/
    done

    # decoder-layer sweep (RT-DETR claims this works without retraining)
    python run_latency.py --models rtdetr-r50 --decoder-layers 6,5,4,3,2,1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench import env, latency, registry
from bench.power import idle_baseline_w


def load_images(image_dir: str, count: int, size: int):
    from PIL import Image

    paths = sorted(
        p for p in Path(image_dir).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:count]
    if not paths:
        raise SystemExit(f"no images found in {image_dir}")
    return [Image.open(p).convert("RGB").resize((size, size)) for p in paths]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all",
                    help="comma-separated keys, or 'all'")
    ap.add_argument("--image-dir", default="data/coco/val2017")
    ap.add_argument("--image-size", type=int, default=640,
                    help="fixed square input; keep identical across models")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32", "amp"])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--repeat-id", type=int, default=1)
    ap.add_argument("--decoder-layers", default=None,
                    help="comma-separated layer counts for the truncation sweep")
    ap.add_argument("--lock-clocks", action="store_true")
    ap.add_argument("--soak-seconds", type=float, default=60.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    environment = env.capture(args.gpu)
    if args.lock_clocks:
        environment["clocks_locked"] = env.lock_clocks(args.gpu)
        if not environment["clocks_locked"]:
            print("WARNING: clock locking failed (needs elevated privileges). "
                  "Run-to-run variance will be uncontrolled; report this.")
    env.write(environment, out_dir / "environment.json")

    print("Measuring idle power baseline...")
    idle_w = idle_baseline_w(args.gpu, seconds=10.0)
    print(f"  idle: {idle_w:.1f} W")

    keys = registry.available() if args.models == "all" else args.models.split(",")
    images = load_images(args.image_dir, max(args.batch_size, 8), args.image_size)
    layer_counts = ([int(x) for x in args.decoder_layers.split(",")]
                    if args.decoder_layers else [None])
    config = f"bs{args.batch_size}_{args.precision}"

    for key in keys:
        print(f"\n=== {key} ({config}) ===")
        try:
            adapter = registry.build(key, dtype=args.precision)
            adapter.load()
        except NotImplementedError as exc:
            print(f"  SKIP: {exc}")
            continue
        except Exception as exc:
            print(f"  FAILED to load: {type(exc).__name__}: {exc}")
            continue

        record = {
            "model": key,
            "label": registry.REGISTRY[key].label,
            "repeat_id": args.repeat_id,
            "clocks_locked": bool(environment.get("clocks_locked")),
            "gpu": (environment.get("gpu") or {}).get("name"),
            "image_size": args.image_size,
            "precision": args.precision,
            "latency": {},
        }

        for n_layers in layer_counts:
            tag = config if n_layers is None else f"{config}_dec{n_layers}"
            if n_layers is not None and not adapter.set_decoder_layers(n_layers):
                print(f"  decoder truncation to {n_layers} unsupported; skipping")
                continue

            print(f"  thermal soak ({args.soak_seconds:.0f}s)...")
            batch = (images * args.batch_size)[:args.batch_size]
            staged = adapter.to_device(adapter.preprocess(batch))
            soak = env.thermal_soak(lambda: adapter.forward(staged),
                                    seconds=args.soak_seconds, index=args.gpu)

            print(f"  timing {args.iters} iters...")
            result = latency.run(
                adapter, images, batch_size=args.batch_size,
                warmup=args.warmup, iters=args.iters,
                gpu_index=args.gpu, idle_w=idle_w,
            )
            result["thermal"] = soak
            result["decoder_layers"] = n_layers
            record["latency"][tag] = result

            mo = result["model_only"]["median_ms"]
            e2e = result["end_to_end"]["median_ms"]
            print(f"    t_model {mo:.2f} ms | t_e2e {e2e:.2f} ms | "
                  f"delta {result['delta_post_ms']:.2f} ms | "
                  f"{result['throughput_ips']:.1f} img/s | "
                  f"{result['energy']['j_per_image']:.2f} J/img")

        path = out_dir / f"{key}__latency__r{args.repeat_id}__{config}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"  wrote {path}")

        del adapter
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    if args.lock_clocks:
        env.reset_clocks(args.gpu)


if __name__ == "__main__":
    main()
