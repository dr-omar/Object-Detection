"""GPU power sampling and energy integration.

Energy per image is absent from the DETR literature even though these models are
marketed for edge deployment, where a joules-per-frame budget often binds before
a latency budget does. A model can win on latency and lose on energy by running
the device at a higher power state.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

import numpy as np


class PowerSampler:
    """Background sampler for instantaneous board power draw.

    Usage:
        with PowerSampler(index=0) as p:
            ...timed work...
        joules = p.energy_j()
    """

    def __init__(self, index: int = 0, interval_s: float = 0.05):
        self.index = index
        self.interval_s = interval_s
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = shutil.which("nvidia-smi") is not None

    def _poll(self) -> float | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.index}",
                 "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            return float(out.stdout.strip())
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            watts = self._poll()
            if watts is not None:
                self.samples.append((time.perf_counter(), watts))
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PowerSampler":
        self.samples.clear()
        if self.available:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)

    # -- results -----------------------------------------------------------
    def energy_j(self, baseline_w: float = 0.0) -> float:
        """Trapezoidal integral of power over the sampled window, in joules.

        Pass the measured idle draw as `baseline_w` to report the marginal energy
        attributable to inference rather than total board draw, which is
        dominated by idle on a large datacenter GPU.
        """
        if len(self.samples) < 2:
            return float("nan")
        t = np.array([s[0] for s in self.samples])
        w = np.array([s[1] for s in self.samples]) - baseline_w
        return float(np.trapezoid(w, t)) if hasattr(np, "trapezoid") \
            else float(np.trapz(w, t))

    def mean_w(self) -> float:
        if not self.samples:
            return float("nan")
        return float(np.mean([s[1] for s in self.samples]))

    def peak_w(self) -> float:
        if not self.samples:
            return float("nan")
        return float(np.max([s[1] for s in self.samples]))


def idle_baseline_w(index: int = 0, seconds: float = 10.0) -> float:
    """Measure idle board power so inference energy can be reported marginally."""
    with PowerSampler(index=index) as sampler:
        time.sleep(seconds)
    return sampler.mean_w()
