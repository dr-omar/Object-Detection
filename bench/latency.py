"""Latency measurement.

Two quantities are measured and never conflated:

  t_model  GPU execution time of the forward pass, timed with CUDA events.
  t_e2e    Wall-clock time from decoded image to final boxes, including
           preprocessing, host-to-device transfer, the forward pass, and output
           decoding (which for NMS-bearing models includes NMS).

Their difference isolates pipeline overhead. That difference is the whole
substance of the end-to-end detectors' claim against NMS-bearing ones, and it is
not measurable from either quantity alone.
"""

from __future__ import annotations

import time
from typing import Any

from .power import PowerSampler
from .stats import summarize, throughput


def _sync(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_model_only(adapter, batch, warmup: int, iters: int) -> list[float]:
    """Time the forward pass alone with CUDA events.

    Inputs are staged on the device once beforehand so that transfer cost is
    excluded. CUDA events are used instead of wall clock because kernel launches
    are asynchronous: a wall-clock timer around an unsynchronized forward pass
    measures launch overhead, not execution.
    """
    import torch

    device_inputs = adapter.to_device(batch)

    for _ in range(warmup):
        adapter.forward(device_inputs)
    _sync(torch)

    samples: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        adapter.forward(device_inputs)
        end_ev.record()
        end_ev.synchronize()
        samples.append(start_ev.elapsed_time(end_ev))
    return samples


def measure_end_to_end(adapter, images, sizes, warmup: int, iters: int,
                       threshold: float = 0.001) -> dict[str, list[float]]:
    """Time the full pipeline, split into its three host-visible stages.

    A single end-to-end number cannot isolate NMS: Python-side image
    preprocessing costs tens of milliseconds and swamps the postprocess
    difference the benchmark exists to measure. Timing preprocess, inference,
    and postprocess separately makes the NMS cost visible.
    """
    import torch

    for _ in range(warmup):
        cpu = adapter.preprocess(images)
        gpu = adapter.to_device(cpu)
        out = adapter.forward(gpu)
        adapter.postprocess(out, sizes, threshold)
    _sync(torch)

    pre_s, inf_s, post_s, total_s = [], [], [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        cpu = adapter.preprocess(images)
        gpu = adapter.to_device(cpu)
        t1 = time.perf_counter()
        out = adapter.forward(gpu)
        _sync(torch)
        t2 = time.perf_counter()
        adapter.postprocess(out, sizes, threshold)
        _sync(torch)
        t3 = time.perf_counter()
        pre_s.append((t1 - t0) * 1000.0)
        inf_s.append((t2 - t1) * 1000.0)
        post_s.append((t3 - t2) * 1000.0)
        total_s.append((t3 - t0) * 1000.0)
    return {"preprocess": pre_s, "inference": inf_s,
            "postprocess": post_s, "total": total_s}


def run(adapter, images, batch_size: int = 1, warmup: int = 50, iters: int = 1000,
        gpu_index: int = 0, idle_w: float = 0.0,
        threshold: float = 0.001) -> dict[str, Any]:
    """Measure one model at one configuration.

    Returns model-only and end-to-end summaries, their difference, peak memory,
    and energy per image.
    """
    import torch

    batch_images = (images * batch_size)[:batch_size]
    sizes = [(im.height, im.width) for im in batch_images]
    cpu_batch = adapter.preprocess(batch_images)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(gpu_index)

    model_samples = measure_model_only(adapter, cpu_batch, warmup, iters)

    with PowerSampler(index=gpu_index) as sampler:
        stages = measure_end_to_end(
            adapter, batch_images, sizes, warmup, iters, threshold)
    energy_j = sampler.energy_j(baseline_w=idle_w)

    # Energy below the idle baseline is impossible: it means the baseline was
    # captured while the device was still boosted from earlier work. Report the
    # unadjusted integral and flag it rather than emitting a negative number.
    energy_valid = energy_j == energy_j and energy_j > 0
    if not energy_valid:
        energy_j = sampler.energy_j(baseline_w=0.0)

    model_stats = summarize(model_samples)
    e2e_stats = summarize(stages["total"])
    stage_stats = {k: summarize(v) for k, v in stages.items()}

    peak_mem_gb = (
        torch.cuda.max_memory_allocated(gpu_index) / 1024 ** 3
        if torch.cuda.is_available() else float("nan")
    )
    n_images = iters * batch_size

    return {
        "batch_size": batch_size,
        "iters": iters,
        "warmup": warmup,
        "model_only": model_stats,
        "end_to_end": e2e_stats,
        "stages": stage_stats,
        "preprocess_ms": stage_stats["preprocess"].get("median_ms"),
        "postprocess_ms": stage_stats["postprocess"].get("median_ms"),
        "delta_post_ms": stage_stats["postprocess"].get("median_ms"),
        "delta_total_ms": (e2e_stats.get("median_ms", float("nan"))
                           - model_stats.get("median_ms", float("nan"))),
        "throughput_ips": throughput(e2e_stats.get("median_ms", float("nan")),
                                     batch_size),
        "peak_mem_gb": peak_mem_gb,
        "energy": {
            "total_j": energy_j,
            "j_per_image": energy_j / n_images if energy_j == energy_j else float("nan"),
            "mean_w": sampler.mean_w(),
            "peak_w": sampler.peak_w(),
            "idle_baseline_w": idle_w,
            "baseline_subtracted": bool(energy_valid),
        },
        "raw_model_only_ms": model_samples,
        "raw_end_to_end_ms": stages["total"],
    }
