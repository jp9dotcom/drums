"""One Euro filter (Casiez, Roussel and Vogel, CHI 2012)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def smoothing_factor(cutoff_hz: float, dt: float) -> float:
    """Weight of the new sample in a first-order low-pass filter."""
    r = 2.0 * math.pi * cutoff_hz * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """Adaptive low-pass filter for an N-dimensional point.

    Slow movement is smoothed heavily (removes jitter); fast movement lightly
    (removes lag). The cutoff depends on the speed of the whole point, not on
    each axis separately, so diagonal movements are not bent.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, and beta >= 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        """Forget all history; the next sample is passed through unchanged."""
        self._t: float | None = None
        self._x: tuple[float, ...] = ()
        self._dx: tuple[float, ...] = ()

    def __call__(self, x: Sequence[float], t: float) -> tuple[float, ...]:
        """Filter sample ``x`` taken at ``t`` seconds."""
        if self._t is None:
            self._t, self._x, self._dx = t, tuple(x), (0.0,) * len(x)
            return self._x
        dt = t - self._t
        if dt <= 0:  # Duplicate or out-of-order sample
            return self._x

        a_d = smoothing_factor(self.d_cutoff, dt)
        self._dx = tuple(
            d + a_d * ((new - old) / dt - d)
            for new, old, d in zip(x, self._x, self._dx, strict=True)
        )
        a = smoothing_factor(self.min_cutoff + self.beta * math.hypot(*self._dx), dt)
        self._x = tuple(old + a * (new - old) for new, old in zip(x, self._x, strict=True))
        self._t = t
        return self._x
