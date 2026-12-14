"""Drum pads and strike detection. No camera or audio access, so fully testable."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from config import DrumsConfig
from drums.synth import SOUNDS

Point = tuple[float, float]


@dataclass(frozen=True)
class Pad:
    """A horizontal playing surface in normalised image coordinates."""

    sound: str
    left: float
    right: float
    surface: float


@dataclass(frozen=True)
class Hit:
    """One strike. ``strength`` is 0-1."""

    pad: Pad
    strength: float


def load_pads(raw: Sequence[dict]) -> list[Pad]:
    """Validate the pads from config.yaml."""
    pads = []
    for entry in raw:
        try:
            pad = Pad(**entry)
        except TypeError as error:
            raise ValueError(f"drums.pads: bad entry {entry!r} ({error})") from error
        if pad.sound not in SOUNDS:
            raise ValueError(f"drums.pads: unknown sound {pad.sound!r}, use {sorted(SOUNDS)}")
        if not (0 <= pad.left < pad.right <= 1 and 0 < pad.surface < 1):
            raise ValueError(f"drums.pads: positions of {pad.sound!r} must be between 0 and 1")
        pads.append(pad)
    return pads


@dataclass
class _Stick:
    """One tracked fingertip. It must rise again before it can make another hit."""

    tip: Point
    t: float
    armed: bool = True


class StrikeDetector:
    """Detects fingertips passing down through a pad's surface."""

    def __init__(self, pads: Sequence[Pad], config: DrumsConfig) -> None:
        self._pads = pads
        self._config = config
        self._sticks: list[_Stick] = []

    def update(self, tips: Sequence[Point], t: float) -> list[Hit]:
        """Feed all visible fingertips of one frame and return the hits."""
        remembered = [s for s in self._sticks if t - s.t <= self._config.hand_lost_s]
        # Pair fingertips with sticks nearest first; the model does not keep hands in order.
        pairs = sorted(
            (math.dist(tip, stick.tip), i, j)
            for i, tip in enumerate(tips)
            for j, stick in enumerate(remembered)
        )
        owner: dict[int, _Stick] = {}
        used: set[int] = set()
        for distance, i, j in pairs:
            if i not in owner and j not in used and distance <= self._config.max_jump:
                owner[i] = remembered[j]
                used.add(j)

        hits = []
        sticks = [s for j, s in enumerate(remembered) if j not in used]
        for i, tip in enumerate(tips):
            stick = owner.get(i)
            if stick is None:
                stick = _Stick(tip, t)
            elif t > stick.t:
                hit = self._strike(stick, tip, t)
                if hit is not None:
                    hits.append(hit)
                stick.tip, stick.t = tip, t
            sticks.append(stick)
        self._sticks = sticks
        return hits

    def _strike(self, stick: _Stick, tip: Point, t: float) -> Hit | None:
        dt = t - stick.t
        vx, vy = (tip[0] - stick.tip[0]) / dt, (tip[1] - stick.tip[1]) / dt
        if vy < -self._config.rearm_speed:
            stick.armed = True
        if not stick.armed or vy < self._config.min_speed:
            return None
        # Looking slightly ahead hides part of the camera and audio delay.
        ahead = tip[1] + vy * self._config.lookahead_s
        for pad in self._pads:
            if not stick.tip[1] < pad.surface <= ahead:
                continue
            x = stick.tip[0] + vx * (pad.surface - stick.tip[1]) / vy  # Where it crosses
            if pad.left <= x <= pad.right:
                stick.armed = False
                span = self._config.full_speed - self._config.min_speed
                loudness = min(1.0, (vy - self._config.min_speed) / span)
                floor = self._config.min_strength
                return Hit(pad, floor + (1 - floor) * loudness)
        return None
