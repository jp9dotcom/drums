"""Records the four corners of the interaction region by holding the fingertip still."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from config import CalibrationConfig
from input.mapping import CORNER_NAMES, Point, check_corners


class CornerCalibrator:
    """Collects one corner per dwell. Independent of camera and UI, so easy to test."""

    def __init__(self, config: CalibrationConfig, start_time: float) -> None:
        self._config = config
        self._ready_at = start_time + config.start_delay_s
        self._dwell: deque[tuple[float, Point]] = deque()
        self.corners: list[Point] = []
        self.progress = 0.0
        self.message = ""

    @property
    def done(self) -> bool:
        """True once four valid corners are recorded."""
        return len(self.corners) == len(CORNER_NAMES)

    @property
    def prompt(self) -> str:
        """Instruction to show the user."""
        if self.done:
            return "Calibration complete"
        step = len(self.corners)
        return f"{step + 1}/4: point at the {CORNER_NAMES[step]} corner, hold still"

    def update(self, tip: Point | None, t: float) -> bool:
        """Feed one fingertip sample (``None`` = no hand). True if a corner was recorded."""
        if self.done or t < self._ready_at:
            return False
        if tip is None or self._too_close(tip):
            self._restart_dwell()
            return False

        self._dwell.append((t, tip))
        # Drop old samples until the oldest one lies near the current fingertip.
        while math.dist(self._dwell[0][1], tip) > self._config.dwell_radius:
            self._dwell.popleft()
        self.progress = min(1.0, (t - self._dwell[0][0]) / self._config.dwell_s)
        if self.progress < 1.0:
            return False

        x, y = np.median([p for _, p in self._dwell], axis=0)
        self.corners.append((float(x), float(y)))
        self.message = ""
        self._restart_dwell()
        if self.done:
            problem = check_corners(self.corners, self._config.min_area)
            if problem:
                self.corners.clear()
                self.message = f"Try again: {problem}"
                self._ready_at = t + self._config.start_delay_s
        return True

    def _too_close(self, tip: Point) -> bool:
        """True while the fingertip is still at a corner that was already recorded."""
        return any(math.dist(tip, c) < self._config.min_corner_distance for c in self.corners)

    def _restart_dwell(self) -> None:
        self._dwell.clear()
        self.progress = 0.0
