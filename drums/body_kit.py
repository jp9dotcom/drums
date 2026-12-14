"""Full-body drumming logic: kit placement and strikes. No camera or audio, so fully testable."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from config import BodyDrumsConfig
from drums.synth import SOUNDS
from tracking.body import ANKLES, ELBOWS, KNUCKLES, NOSE, SHOULDERS, TOES, WRISTS, Body, Point


@dataclass(frozen=True)
class Drum:
    """A drum or cymbal, in shoulder widths from the point between the shoulders (y down)."""

    sound: str
    x: float
    y: float
    size: float


@dataclass(frozen=True)
class Placement:
    """Where the kit is in the picture: shoulder centre and shoulder width, in image heights."""

    centre: Point
    scale: float

    def to_image(self, x: float, y: float) -> Point:
        """Convert kit coordinates to image heights."""
        return self.centre[0] + x * self.scale, self.centre[1] + y * self.scale

    def to_kit(self, point: Point) -> Point:
        """Convert image heights to kit coordinates."""
        return (
            (point[0] - self.centre[0]) / self.scale,
            (point[1] - self.centre[1]) / self.scale,
        )


@dataclass(frozen=True)
class Strike:
    """A finished downward stroke; ``speed`` is its peak in shoulder widths per second."""

    point: Point
    speed: float


@dataclass(frozen=True)
class BodyHit:
    """A sound to play. ``strength`` is 0-1."""

    sound: str
    strength: float


def load_drums(raw: Sequence[dict], left_handed: bool) -> list[Drum]:
    """Validate the kit from config.yaml, mirroring it for left-handed players."""
    drums = []
    for entry in raw:
        try:
            drum = Drum(**entry)
        except TypeError as error:
            raise ValueError(f"body_drums.kit: bad entry {entry!r} ({error})") from error
        if drum.sound not in SOUNDS:
            raise ValueError(f"body_drums.kit: unknown sound {drum.sound!r}, use {sorted(SOUNDS)}")
        if drum.size <= 0:
            raise ValueError(f"body_drums.kit: size of {drum.sound!r} must be positive")
        drums.append(Drum(drum.sound, -drum.x, drum.y, drum.size) if left_handed else drum)
    return drums


class StopDetector:
    """Detects the end of a fast downward stroke of one stick or foot.

    There is no surface in the air, so a hit is the moment a fast downward movement stops.
    This fires while it is still braking, slightly before the lowest point, to save time.
    """

    def __init__(
        self, min_speed: float, min_travel: float, stop_ratio: float, min_gap_s: float, lost_s: float
    ) -> None:
        self._min_speed = min_speed
        self._min_travel = min_travel
        self._stop_ratio = stop_ratio
        self._min_gap_s = min_gap_s
        self._lost_s = lost_s
        self._last_strike = float("-inf")
        self._last: tuple[float, Point] | None = None
        self._restart(0.0)

    def _restart(self, y: float) -> None:
        self._top, self._peak, self._fired = y, 0.0, False

    def update(self, point: Point | None, t: float) -> Strike | None:
        """Feed one position in shoulder widths (``None`` = not visible)."""
        if point is None:
            return None
        previous, self._last = self._last, (t, point)
        if previous is None or t - previous[0] > self._lost_s:
            self._restart(point[1])
            return None
        dt = t - previous[0]
        if dt <= 0:
            return None
        speed = (point[1] - previous[1][1]) / dt
        self._peak = max(self._peak, speed)
        lowest = max(point, previous[1], key=lambda p: p[1])
        strike = None
        if (
            not self._fired
            and self._peak >= self._min_speed
            and speed < self._stop_ratio * self._peak
            and lowest[1] - self._top >= self._min_travel
            and t - self._last_strike >= self._min_gap_s
        ):
            strike, self._fired, self._last_strike = Strike(lowest, self._peak), True, t
        if speed <= 0:  # Rising: the next stroke starts here
            self._restart(point[1])
        return strike


class KitFitter:
    """Places the kit when the player has sat still for a moment."""

    def __init__(self, config: BodyDrumsConfig) -> None:
        self._config = config
        self._samples: deque[tuple[float, Point, float]] = deque()
        self._hands_up_since: float | None = None
        self.placement: Placement | None = None
        self.progress = 0.0
        self.too_close = False

    def update(self, body: Body | None, t: float) -> None:
        """Feed one frame. Raising both hands above the head for a while starts again."""
        hands_up = body is not None and self._hands_up(body)
        if self.placement is not None:
            if not hands_up:
                self._hands_up_since = None
            elif self._hands_up_since is None:
                self._hands_up_since = t
            elif t - self._hands_up_since >= self._config.refit_hold_s:
                self.placement, self._hands_up_since = None, None
                self._samples.clear()
            return

        visible = self._config.min_visibility
        if body is None or hands_up or not body.visible(NOSE, *SHOULDERS, minimum=visible):
            self._samples.clear()
            self.progress = 0.0
            return
        a, b = (body.points[i] for i in SHOULDERS)
        self.too_close = math.dist(a, b) > self._config.max_shoulder_width
        if self.too_close:
            self._samples.clear()
            self.progress = 0.0
            return
        self._samples.append((t, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), math.dist(a, b)))
        centre, width = self._samples[-1][1:]
        # Keep only the samples since the player last moved.
        while (
            math.dist(self._samples[0][1], centre) > self._config.fit_tolerance * width
            or abs(self._samples[0][2] - width) > self._config.fit_tolerance * width
        ):
            self._samples.popleft()
        self.progress = min(1.0, (t - self._samples[0][0]) / self._config.fit_hold_s)
        if self.progress >= 1.0:
            x, y = np.median([s[1] for s in self._samples], axis=0)
            scale = float(np.median([s[2] for s in self._samples]))
            self.placement = Placement((float(x), float(y)), max(scale, 1e-3))
            self._samples.clear()
            self.progress = 0.0

    def _hands_up(self, body: Body) -> bool:
        nose = body.points[NOSE][1]
        seen = body.visible(NOSE, minimum=self._config.min_visibility)
        return seen and all(body.points[i][1] < nose for i in WRISTS)


class BodyDrummer:
    """Turns body positions into drum hits."""

    def __init__(self, config: BodyDrumsConfig, mirrored: bool) -> None:
        self._config = config
        self.drums = load_drums(config.kit, config.left_handed)
        self.fitter = KitFitter(config)
        # The model names sides as in an unmirrored photo, so a mirrored image swaps them.
        left, right = (1, 0) if mirrored else (0, 1)
        kick_side, other_side = (left, right) if config.left_handed else (right, left)
        self._pedals = [(kick_side, config.kick_foot_sound), (other_side, config.other_foot_sound)]
        for _, sound in self._pedals:
            if sound and sound not in SOUNDS:
                raise ValueError(f"body_drums: unknown pedal sound {sound!r}")
        self.sticks: list[tuple[Point, Point] | None] = [None, None]  # Hand and tip, for drawing
        self.feet_visible = False
        self._reset()

    def _reset(self) -> None:
        c = self._config
        self._hands = [
            StopDetector(c.hand_min_speed, c.hand_min_travel, c.stop_ratio, c.min_gap_s, c.lost_s)
            for _ in range(2)
        ]
        self._feet = [
            StopDetector(c.foot_min_speed, c.foot_min_travel, c.stop_ratio, c.min_gap_s, c.lost_s)
            for _ in range(2)
        ]

    def update(self, body: Body | None, t: float) -> list[BodyHit]:
        """Feed one frame and return the sounds to play."""
        visible = self._config.min_visibility
        self.sticks = [self._stick(body, side) if body else None for side in (0, 1)]
        self.feet_visible = body is not None and all(
            body.visible(ANKLES[side], TOES[side], minimum=visible) for side, _ in self._pedals[:1]
        )
        had_kit = self.fitter.placement is not None
        self.fitter.update(body, t)
        placement = self.fitter.placement
        if placement is None:
            if had_kit:
                self._reset()
            return []

        hits = []
        for detector, stick in zip(self._hands, self.sticks, strict=True):
            strike = detector.update(placement.to_kit(stick[1]) if stick else None, t)
            drum = self._nearest_drum(strike.point) if strike else None
            if strike and drum:
                c = self._config
                strength = self._strength(strike.speed, c.hand_min_speed, c.hand_full_speed)
                hits.append(BodyHit(drum.sound, strength))
        for side, sound in self._pedals:
            seen = body is not None and body.visible(TOES[side], minimum=visible)
            toe = placement.to_kit(body.points[TOES[side]]) if body and seen else None
            strike = self._feet[side].update(toe, t)
            if strike and sound:
                c = self._config
                strength = self._strength(strike.speed, c.foot_min_speed, c.foot_full_speed)
                hits.append(BodyHit(sound, strength))
        return hits

    def _stick(self, body: Body, side: int) -> tuple[Point, Point] | None:
        """Hand position and the tip of a virtual drumstick that continues the forearm."""
        if not body.visible(WRISTS[side], minimum=self._config.min_visibility):
            return None
        elbow, hand = body.points[ELBOWS[side]], body.points[KNUCKLES[side]]
        k = self._config.stick_length
        return hand, (hand[0] + k * (hand[0] - elbow[0]), hand[1] + k * (hand[1] - elbow[1]))

    def _nearest_drum(self, point: Point) -> Drum | None:
        """The drum closest to a strike, relative to its size, or ``None`` if all are far away."""

        def distance(drum: Drum) -> float:
            return math.dist(point, (drum.x, drum.y)) / drum.size

        best = min(self.drums, key=distance, default=None)
        return best if best and distance(best) <= self._config.hit_radius else None

    def _strength(self, speed: float, slowest: float, full: float) -> float:
        loudness = min(1.0, max(0.0, (speed - slowest) / (full - slowest)))
        return self._config.min_strength + (1 - self._config.min_strength) * loudness
