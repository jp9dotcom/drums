"""Cursor position: smoothing, freezing, and absolute or relative movement."""

from __future__ import annotations

import math
from collections import deque

from config import FilterConfig, MappingConfig
from input.filters import OneEuroFilter
from input.mapping import AbsoluteMapper, Point

ABSOLUTE, RELATIVE = "absolute", "relative"
MODES = (ABSOLUTE, RELATIVE)


def acceleration_gain(speed: float, config: MappingConfig) -> float:
    """Relative-mode gain: low for slow, precise movement and high for fast movement."""
    span = config.relative_fast_speed - config.relative_slow_speed
    x = min(1.0, max(0.0, (speed - config.relative_slow_speed) / span))
    smooth = x * x * (3 - 2 * x)
    return config.relative_min_gain + smooth * (config.relative_max_gain - config.relative_min_gain)


class Pointer:
    """Computes the normalised cursor position from fingertip positions.

    After a freeze the cursor continues from where it was frozen instead of jumping to the
    finger. In absolute mode the difference is removed only while the hand moves, so a still
    hand never sees the cursor drift.
    """

    def __init__(
        self, mapper: AbsoluteMapper, mapping: MappingConfig, smoothing: FilterConfig
    ) -> None:
        if mapping.mode not in MODES:
            raise ValueError(f"mapping.mode must be one of {MODES}")
        self.mapper = mapper
        self.mode = mapping.mode
        self.position: Point = (0.5, 0.5)
        self.frozen = False
        self._config = mapping
        self._filter = OneEuroFilter(smoothing.min_cutoff, smoothing.beta, smoothing.d_cutoff)
        self._history: deque[tuple[float, Point]] = deque()
        self.restart()

    def restart(self) -> None:
        """Start fresh, e.g. when the hand reappears: no smoothing history and no offset."""
        self.frozen = False
        self._filter.reset()
        self._history.clear()
        self._previous: tuple[float, Point] | None = None
        self._offset: Point = (0.0, 0.0)
        self._keep_position = False

    def follow(self, tip: Point, t: float) -> None:
        """Move according to the fingertip (normalised image coordinates)."""
        absolute = self.mode == ABSOLUTE
        x, y = self._filter(self.mapper(tip) if absolute else tip, t)
        if absolute:
            self._follow_absolute((x, y))
        else:
            self._follow_relative((x, y), t)
        self._previous = (t, (x, y))
        self._history.append((t, self.position))
        while t - self._history[0][0] > self._config.history_s:
            self._history.popleft()

    def freeze(self, since: float) -> None:
        """Hold the cursor where it was at time ``since``."""
        if self._history:
            earlier = [p for time, p in self._history if time <= since]
            self.position = earlier[-1] if earlier else self._history[0][1]
        self.frozen = True

    def unfreeze(self) -> None:
        """Let the cursor follow the hand again, continuing from the frozen position."""
        self.frozen = False
        self._filter.reset()
        self._history.clear()
        self._previous = None
        self._keep_position = True

    def _follow_absolute(self, target: Point) -> None:
        if self._keep_position:
            self._offset = (self.position[0] - target[0], self.position[1] - target[1])
            self._keep_position = False
        elif self._previous is not None:
            moved = math.dist(target, self._previous[1])
            fade = math.exp(-moved / self._config.recenter_distance)
            self._offset = (self._offset[0] * fade, self._offset[1] * fade)
        self._move((target[0] + self._offset[0], target[1] + self._offset[1]))

    def _follow_relative(self, tip: Point, t: float) -> None:
        if self._previous is None or t <= self._previous[0]:
            return
        then, last = self._previous
        dx, dy = tip[0] - last[0], tip[1] - last[1]
        gain = acceleration_gain(math.hypot(dx, dy) / (t - then), self._config)
        self._move((self.position[0] + dx * gain, self.position[1] + dy * gain))

    def _move(self, point: Point) -> None:
        self.position = (min(1.0, max(0.0, point[0])), min(1.0, max(0.0, point[1])))
