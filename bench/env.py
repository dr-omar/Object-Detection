"""Environment capture and hardware control.

Every number the benchmark produces is only interpretable alongside the exact
stack that produced it. This module snapshots that stack into JSON and provides
the two hardware-control steps that make repeated runs comparable: clock locking
and a thermal soak.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or None
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    try:
        module = __import__(name)
        return getattr(module, "__version__", None)
    except Exception:
        return None


def gpu_info(index: int = 0) -> dict[str, Any]:
    """Query the target GPU. Returns empty dict when nvidia-smi is unavailable."""
    fields = (
        "name,driver_version,memory.total,power.limit,"
        "clocks.max.graphics,compute_cap"
    )
    raw = _run([
        "nvidia-smi", f"--id={index}", f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return {}
    parts = [p.strip() for p in raw.split(",")]
    keys = [
        "name", "driver_version", "memory_total_mib", "power_limit_w",
        "max_graphics_clock_mhz", "compute_capability",
    ]
    return dict(zip(keys, parts))


def capture(index: int = 0) -> dict[str, Any]:
    """Snapshot the full software and hardware stack."""
    info: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or None,
        "packages": {
            name: _pkg_version(name)
            for name in ("torch", "torchvision", "transformers", "ultralytics",
                         "numpy", "PIL", "pycocotools", "tensorrt")
        },
        "gpu": gpu_info(index),
        "harness_commit": _run(["git", "rev-parse", "HEAD"]),
    }

    try:
        import torch

        info["torch_detail"] = {
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_count": torch.cuda.device_count(),
            "device_name": (
                torch.cuda.get_device_name(index)
                if torch.cuda.is_available() else None
            ),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        }
    except Exception:
        info["torch_detail"] = None

    return info


def lock_clocks(index: int = 0, graphics_mhz: int | None = None) -> bool:
    """Pin the graphics clock so boost behaviour does not vary between runs.

    Requires elevated privileges. Returns False if locking failed, in which case
    the run is still valid but its variance must be reported as uncontrolled.
    """
    if graphics_mhz is None:
        info = gpu_info(index)
        if not info.get("max_graphics_clock_mhz"):
            return False
        # Back off from the maximum so the pinned clock is thermally sustainable.
        graphics_mhz = int(float(info["max_graphics_clock_mhz"]) * 0.85)

    result = _run(["nvidia-smi", f"--id={index}", f"--lock-gpu-clocks={graphics_mhz}"])
    return result is not None


def reset_clocks(index: int = 0) -> None:
    _run(["nvidia-smi", f"--id={index}", "--reset-gpu-clocks"])


def temperature(index: int = 0) -> float | None:
    raw = _run([
        "nvidia-smi", f"--id={index}",
        "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits",
    ])
    return float(raw) if raw else None


def thermal_soak(run_once, seconds: float = 60.0, index: int = 0,
                 plateau_c: float = 1.0, min_fraction: float = 0.5) -> dict[str, Any]:
    """Warm the device under load until its temperature plateaus.

    A cold GPU boosts higher than a hot one, so measurements taken immediately
    after load are optimistic in a way that varies with how long the previous
    model ran.

    The plateau test alone is not sufficient to end the soak. Temperature is
    sampled through nvidia-smi, which is slow relative to a forward pass, so a
    device that is merely *already warm* satisfies "last five readings within
    1 C" after about a second of work -- reporting a 0.8 s soak that warmed
    nothing. The soak therefore always runs at least `min_fraction` of the
    requested duration before the plateau test can end it.
    """
    start = time.time()
    history: list[float] = []
    floor = seconds * min_fraction
    while True:
        elapsed = time.time() - start
        if elapsed >= seconds:
            break
        run_once()
        temp = temperature(index)
        if temp is not None:
            history.append(temp)
            if (elapsed >= floor and len(history) >= 6
                    and max(history[-5:]) - min(history[-5:]) < plateau_c):
                break

    elapsed = time.time() - start
    return {
        "soak_seconds": round(elapsed, 1),
        "requested_seconds": seconds,
        "sufficient": elapsed >= floor,
        "temp_start_c": history[0] if history else None,
        "temp_end_c": history[-1] if history else None,
        "temp_rise_c": (history[-1] - history[0]) if len(history) > 1 else None,
        "samples": len(history),
    }


def write(info: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2))
