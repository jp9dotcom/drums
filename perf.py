"""Rolling per-stage timing statistics."""

from __future__ import annotations

from collections import deque

import numpy as np


class PerfStats:
    """Collects recent stage durations (ms) and the rate of completed frames."""

    def __init__(self, window: int) -> None:
        self._window = window
        self._stages: dict[str, deque[float]] = {}
        self._ticks: deque[float] = deque(maxlen=window)

    def add(self, stage: str, ms: float) -> None:
        """Record one duration for ``stage``."""
        self._stages.setdefault(stage, deque(maxlen=self._window)).append(ms)

    def tick(self, t: float) -> None:
        """Record that a frame completed at time ``t`` (seconds)."""
        self._ticks.append(t)

    @property
    def fps(self) -> float:
        """Average completed frames per second over the window."""
        if len(self._ticks) < 2:
            return 0.0
        span = self._ticks[-1] - self._ticks[0]
        return (len(self._ticks) - 1) / span if span > 0 else 0.0

    def percentile(self, stage: str, q: float) -> float:
        """Return percentile ``q`` (0-100) of a stage, or 0 if it has no samples."""
        samples = self._stages.get(stage)
        return float(np.percentile(samples, q)) if samples else 0.0

    def summary(self) -> str:
        """One log line with the median and 95th percentile of every stage."""
        parts = [
            f"{name} {self.percentile(name, 50):.1f}/{self.percentile(name, 95):.1f}"
            for name in self._stages
        ]
        return f"{self.fps:.1f} fps | ms p50/p95: " + ", ".join(parts)
