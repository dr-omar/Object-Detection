"""Summary statistics for latency samples.

Latency distributions are right-skewed: a scheduler hiccup or a memory-allocator
stall adds a long tail but nothing pulls the distribution left. The mean is
therefore dragged upward by tail events and is not a good estimate of typical
latency, so this module reports the median with an interquartile range and treats
run-to-run variation separately from within-run variation.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def summarize(samples: Sequence[float]) -> dict[str, float]:
    """Robust summary of one run's per-iteration latencies (milliseconds)."""
    arr = np.asarray(list(samples), dtype=float)
    if arr.size == 0:
        return {}
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median_ms": float(med),
        "iqr_ms": float(q3 - q1),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def _t_critical(df: int, confidence: float = 0.95) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(0.5 + confidence / 2.0, df))
    except Exception:
        # Fallback table for the small df this harness produces.
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
        return table.get(df, 1.96)


def across_runs(run_medians: Sequence[float],
                confidence: float = 0.95) -> dict[str, float]:
    """Aggregate independent repeats into a point estimate with a CI.

    Repeats must come from separate process launches. Repeating inside one
    process shares allocator state, autotuner caches, and thermal history, so it
    understates true variability.
    """
    arr = np.asarray(list(run_medians), dtype=float)
    if arr.size == 0:
        return {}
    mean = float(arr.mean())
    if arr.size == 1:
        return {"runs": 1, "mean_ms": mean, "ci95_ms": float("nan"),
                "spread_pct": float("nan")}
    sd = float(arr.std(ddof=1))
    half = _t_critical(arr.size - 1, confidence) * sd / math.sqrt(arr.size)
    return {
        "runs": int(arr.size),
        "mean_ms": mean,
        "sd_ms": sd,
        "ci95_ms": float(half),
        "spread_pct": float(100.0 * (arr.max() - arr.min()) / mean) if mean else 0.0,
    }


def separated(a: dict, b: dict) -> bool:
    """Do two models' confidence intervals fail to overlap?

    Use this before claiming one model is faster. Reported differences in the
    DETR literature are frequently smaller than the run-to-run spread, which is
    the specific failure this benchmark is designed to expose.
    """
    for d in (a, b):
        if not d or math.isnan(d.get("ci95_ms", float("nan"))):
            return False
    lo_a, hi_a = a["mean_ms"] - a["ci95_ms"], a["mean_ms"] + a["ci95_ms"]
    lo_b, hi_b = b["mean_ms"] - b["ci95_ms"], b["mean_ms"] + b["ci95_ms"]
    return hi_a < lo_b or hi_b < lo_a


def throughput(median_ms: float, batch_size: int) -> float:
    """Images per second implied by a per-batch latency."""
    return (batch_size * 1000.0 / median_ms) if median_ms > 0 else float("nan")
