#!/usr/bin/env python3
"""Confirm the running code is the fixed version before debugging further.

Chasing a bug that was already fixed, in a file that was never copied, is an
easy way to lose an afternoon. Run this first.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

CHECKS = [
    ("version-proof NMS loader", "bench.registry", "_load_nms", None),
    ("letterbox preprocessing", "bench.registry",
     "UltralyticsAdapter._letterbox_one", None),
    ("inference-tensor clone", "bench.registry",
     "UltralyticsAdapter.postprocess", "preds.clone()"),
    ("three-way latency split", "bench.latency",
     "measure_end_to_end", 'return {"preprocess"'),
    ("published-AP sanity check", "bench.report", "sanity_check", None),
]


def resolve(module_name: str, dotted: str):
    mod = __import__(module_name, fromlist=["_"])
    obj = mod
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def main() -> int:
    print(f"running from: {Path(__file__).resolve().parent}")
    print(f"python:       {sys.executable}\n")

    failed = []
    for label, module_name, dotted, needle in CHECKS:
        try:
            obj = resolve(module_name, dotted)
            if needle is not None:
                src = inspect.getsource(obj)
                if needle not in src:
                    raise AssertionError(f"missing {needle!r}")
            print(f"  OK    {label}")
        except Exception as exc:
            print(f"  STALE {label}  ({type(exc).__name__}: {exc})")
            failed.append(label)

    # the specific line that appeared in the old traceback
    try:
        src = inspect.getsource(resolve("bench.registry",
                                        "UltralyticsAdapter.postprocess"))
        if "ops.non_max_suppression" in src:
            print("\n  STALE registry.py still calls ops.non_max_suppression "
                  "directly -- this is the old file.")
            failed.append("registry.py is the old version")
    except Exception:
        pass

    if failed:
        print(f"\n{len(failed)} stale component(s). Copy the current "
              f"detr_bench/ over your working directory and re-run.")
        return 1
    print("\nAll components current. Safe to run diagnose.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())