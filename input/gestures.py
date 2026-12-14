"""Turns hand landmarks into gestures. No camera, mouse or clock access, so fully testable."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

from config import GestureConfig
from tracking.hands import Hand

Vector = tuple[float, float]

WRIST, THUMB_TIP, INDEX_KNUCKLE, MIDDLE_KNUCKLE, PINKY_KNUCKLE = 0, 4, 5, 9, 17
INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 8, 12, 16, 20
_FINGERTIPS = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)


@dataclass(frozen=True)
class HandPose:
    """Description of a hand. Distances are in hand sizes, positions in image heights."""

    index_pinch: float  # Thumb tip to index tip
    middle_pinch: float  # Thumb tip to middle tip
    extension: tuple[float, float, float, float]  # Index..pinky: about 1.3 straight, 0.7 curled
    spread: float  # Index tip to pinky tip
    knuckle: Vector  # Index knuckle position; hardly moves while pinching
    two_finger_y: float  # Mean height of index and middle tips
    size: float  # Hand size in image heights

    def moved_since(self, knuckle: Vector) -> float:
        """Distance in hand sizes from an earlier knuckle position.

        Scaling the difference, not each position, matters: otherwise a small change in
        measured hand size would look like a large movement.
        """
        return math.dist(self.knuckle, knuckle) / self.size


def measure_pose(hand: Hand, aspect: float, palm_width_scale: float) -> HandPose:
    """Measure a hand. ``aspect`` is image width / height."""
    # Equal units on both axes: fractions of the image height.
    points = [(x * aspect, y) for x, y in hand.landmarks]

    # The wrist-to-knuckle length looks shorter when the hand points at the camera, the palm
    # width when the hand is side-on. The larger of the two is right in either case.
    length = math.dist(points[WRIST], points[MIDDLE_KNUCKLE])
    width = math.dist(points[INDEX_KNUCKLE], points[PINKY_KNUCKLE])
    size = max(length, width * palm_width_scale, 1e-6)

    def extension(tip: int) -> float:
        # 3D landmarks, so a finger pointing at the camera does not look curled.
        wrist, joint = hand.world[WRIST], hand.world[tip - 2]
        return math.dist(wrist, hand.world[tip]) / max(math.dist(wrist, joint), 1e-6)

    return HandPose(
        index_pinch=math.dist(points[THUMB_TIP], points[INDEX_TIP]) / size,
        middle_pinch=math.dist(points[THUMB_TIP], points[MIDDLE_TIP]) / size,
        extension=tuple(extension(tip) for tip in _FINGERTIPS),  # type: ignore[arg-type]
        spread=math.dist(points[INDEX_TIP], points[PINKY_TIP]) / size,
        knuckle=points[INDEX_KNUCKLE],
        two_finger_y=(points[INDEX_TIP][1] + points[MIDDLE_TIP][1]) / 2,
        size=size,
    )


class PinchDetector:
    """Hysteresis and debounce for one finger: one physical pinch gives one ``just_closed``."""

    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self.closed = False
        self.just_closed = False
        self._armed = False  # Must be seen open first, so a hand appearing pinched does nothing
        self._count = 0

    def update(self, distance: float, usable: bool) -> None:
        """Feed one distance. ``usable`` is False while the finger is curled into the palm."""
        self.just_closed = False
        if self.closed:
            self._count = self._count + 1 if distance > self._config.pinch_open else 0
            if self._count >= self._config.confirm_frames:
                self.closed, self._armed, self._count = False, True, 0
            return
        if not usable:
            self._armed, self._count = False, 0
        elif distance > self._config.pinch_open:
            self._armed, self._count = True, 0
        elif self._armed and distance < self._config.pinch_close:
            self._count += 1
            if self._count >= self._config.confirm_frames:
                self.closed, self.just_closed, self._count = True, True, 0
        else:
            self._count = 0


class Phase(Enum):
    """What the hand is currently doing."""

    POINT = "POINT"  # Cursor follows the fingertip
    CURLED = "CURLED"  # Index finger folded: cursor rests (lift the finger to continue)
    CLOSING = "CLOSING"  # A pinch is starting: cursor frozen at its earlier position
    PINCH = "PINCH"  # Thumb-index closed, not moved yet
    DRAG = "DRAG"  # Thumb-index closed and moving
    RIGHT = "RIGHT"  # Thumb-middle closed
    SCROLL = "SCROLL"  # Two fingers up
    SETTLE = "SETTLE"  # Fingers reopening: cursor still frozen


class Action(Enum):
    """Something the pipeline must do."""

    CLICK = "click"
    RIGHT_CLICK = "right click"
    DRAG_START = "drag start"
    DRAG_END = "drag end"
    SCROLL = "scroll"
    TOGGLE_PAUSE = "toggle pause"


@dataclass(frozen=True)
class Event:
    """An action; ``amount`` is wheel notches for SCROLL (positive = up)."""

    action: Action
    amount: float = 0.0


class GestureMachine:
    """Recognises gestures from a stream of hand poses.

    A click is sent when the pinch opens, not when it closes. That is when buttons react to a
    real mouse too, and it lets a pinch become a drag, or be cancelled by losing the hand.
    """

    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self._palm_armed = True
        self.reset()

    def reset(self) -> None:
        """Forget any gesture in progress."""
        self.phase = Phase.POINT
        self.frozen_since = 0.0  # When the pinch began; the cursor is put back to where it was then
        self.palm_progress = 0.0
        self._index = PinchDetector(self._config)
        self._middle = PinchDetector(self._config)
        self._history: deque[tuple[float, float, float]] = deque()  # time, index, middle distance
        self._phase_since = 0.0
        self._last_seen = float("-inf")
        self._pinch_knuckle: Vector = (0.0, 0.0)
        self._scroll_seen: float | None = None
        self._scroll_anchor = 0.0
        self._palm_since: float | None = None
        self._palm_knuckle: Vector = (0.0, 0.0)

    @property
    def cursor_frozen(self) -> bool:
        """True while the cursor must not follow the hand."""
        return self.phase not in (Phase.POINT, Phase.DRAG)

    def update(self, pose: HandPose | None, t: float) -> list[Event]:
        """Process one frame (``None`` = no hand) and return the actions it causes."""
        if pose is None:
            return self._hand_missing(t)
        if t - self._last_seen > self._config.hand_lost_s:
            self.reset()
        self._last_seen = t

        self._history.append((t, pose.index_pinch, pose.middle_pinch))
        while t - self._history[0][0] > self._config.onset_window_s:
            self._history.popleft()
        curled = [e < self._config.finger_curled_below for e in pose.extension]
        self._index.update(pose.index_pinch, usable=not curled[0])
        self._middle.update(pose.middle_pinch, usable=not curled[1])

        if self._palm_held(pose, t):
            return [Event(Action.TOGGLE_PAUSE)]
        return self._advance(pose, curled, t)

    def _hand_missing(self, t: float) -> list[Event]:
        """Tolerate short dropouts, then end the gesture. A lost hand never clicks."""
        if t - self._last_seen <= self._config.hand_lost_s:
            return []
        events = [Event(Action.DRAG_END)] if self.phase is Phase.DRAG else []
        self.reset()
        return events

    def _enter(self, phase: Phase, t: float) -> None:
        self.phase = phase
        self._phase_since = t

    def _advance(self, pose: HandPose, curled: list[bool], t: float) -> list[Event]:
        """Run the state machine for one frame."""
        elapsed = t - self._phase_since

        if self.phase is Phase.PINCH:
            if not self._index.closed:
                self._enter(Phase.SETTLE, t)
                return [Event(Action.CLICK)]
            if pose.moved_since(self._pinch_knuckle) > self._config.drag_threshold:
                self._enter(Phase.DRAG, t)
                return [Event(Action.DRAG_START)]
            return []
        if self.phase is Phase.DRAG:
            if not self._index.closed:
                self._enter(Phase.SETTLE, t)
                return [Event(Action.DRAG_END)]
            return []
        if self.phase is Phase.RIGHT:
            if not self._middle.closed:
                self._enter(Phase.SETTLE, t)
            return []
        if self.phase is Phase.SCROLL:
            return self._scroll(pose, t)

        # POINT, CURLED, CLOSING or SETTLE: a new gesture may start.
        pressed = self._pressed_finger(pose)
        if pressed is not None:
            if not self.cursor_frozen:
                self.frozen_since = self._onset(pressed, t)
            if pressed == 1:
                self._pinch_knuckle = pose.knuckle
                self._enter(Phase.PINCH, t)
                return []
            self._enter(Phase.RIGHT, t)
            return [Event(Action.RIGHT_CLICK)]

        if self._scroll_pose_held(pose, t):
            if not self.cursor_frozen:
                self.frozen_since = t - self._config.scroll_confirm_s
            self._scroll_anchor = pose.two_finger_y
            self._enter(Phase.SCROLL, t)
            return []

        if self.phase is Phase.CLOSING:
            reopened = min(pose.index_pinch, pose.middle_pinch) > self._config.pinch_open
            if elapsed > self._config.freeze_timeout_s or (
                reopened and self._closing_finger(pose, curled) is None
            ):
                self._enter(Phase.POINT, t)
        elif self.phase is Phase.SETTLE:
            if elapsed >= self._config.settle_s:
                self._enter(Phase.POINT, t)
        elif self.phase is Phase.CURLED:
            if not curled[0]:
                self._enter(Phase.POINT, t)
        else:
            closing = self._closing_finger(pose, curled)
            if closing is not None:
                self.frozen_since = self._onset(closing, t)
                self._enter(Phase.CLOSING, t)
            elif curled[0]:
                self.frozen_since = t
                self._enter(Phase.CURLED, t)
        return []

    # --- Pinches ---------------------------------------------------------------------------

    def _pressed_finger(self, pose: HandPose) -> int | None:
        """1 = index, 2 = middle, None = no new pinch. If both are close, the closer one wins."""
        if self._index.just_closed and (
            pose.index_pinch <= pose.middle_pinch or not self._middle.closed
        ):
            return 1
        if self._middle.just_closed and pose.middle_pinch < pose.index_pinch:
            return 2
        return None

    def _closing_finger(self, pose: HandPose, curled: list[bool]) -> int | None:
        """Which finger is moving towards the thumb fast enough to be starting a pinch."""
        t = self._history[-1][0]
        past = next(s for s in self._history if t - s[0] <= self._config.freeze_window_s)
        if t <= past[0]:
            return None
        for finger, distance in ((1, pose.index_pinch), (2, pose.middle_pinch)):
            speed = (past[finger] - distance) / (t - past[0])
            near = distance < self._config.freeze_below
            if near and speed > self._config.freeze_speed and not curled[finger - 1]:
                return finger
        return None

    def _onset(self, finger: int, t: float) -> float:
        """When the pinch began: the last time the finger was about as far open as it got."""
        widest = max(s[finger] for s in self._history)
        starts = [s[0] for s in self._history if s[finger] >= widest - self._config.onset_margin]
        return starts[-1] if starts else t

    # --- Scroll ----------------------------------------------------------------------------

    def _is_scroll_pose(self, pose: HandPose) -> bool:
        index, middle, ring, pinky = pose.extension
        straight = self._config.finger_extended_above
        return min(index, middle) > straight and max(ring, pinky) < straight

    def _scroll_pose_held(self, pose: HandPose, t: float) -> bool:
        if not self._is_scroll_pose(pose):
            self._scroll_seen = None
            return False
        if self._scroll_seen is None:
            self._scroll_seen = t
        return t - self._scroll_seen >= self._config.scroll_confirm_s

    def _scroll(self, pose: HandPose, t: float) -> list[Event]:
        if self._is_scroll_pose(pose):
            self._scroll_seen = t
        elif self._scroll_seen is None or t - self._scroll_seen > self._config.scroll_confirm_s:
            self._scroll_seen = None
            self._enter(Phase.SETTLE, t)
            return []
        else:
            return []  # Fingers are folding; their movement is not scrolling
        # Whole steps from an anchor: tremor smaller than one step does nothing.
        step = self._config.scroll_step_notches
        moved = (self._scroll_anchor - pose.two_finger_y) / self._config.scroll_notch_distance
        steps = math.trunc(moved / step)
        if steps == 0:
            return []
        self._scroll_anchor -= steps * step * self._config.scroll_notch_distance
        direction = -1 if self._config.scroll_natural else 1
        return [Event(Action.SCROLL, direction * steps * step)]

    # --- Open palm -------------------------------------------------------------------------

    def _palm_held(self, pose: HandPose, t: float) -> bool:
        """True once per palm, after it has been held open and still for long enough."""
        is_palm = (
            min(pose.extension) > self._config.finger_extended_above
            and pose.index_pinch > self._config.palm_min_thumb
            and pose.spread > self._config.palm_min_spread
            and self.phase in (Phase.POINT, Phase.SETTLE, Phase.CLOSING, Phase.CURLED)
        )
        if not is_palm:
            self._palm_armed, self._palm_since, self.palm_progress = True, None, 0.0
            return False
        if not self._palm_armed:  # Still the palm that caused the last toggle
            return False
        moved = pose.moved_since(self._palm_knuckle) > self._config.palm_max_move
        if self._palm_since is None or moved:
            self._palm_since, self._palm_knuckle = t, pose.knuckle
        self.palm_progress = min(1.0, (t - self._palm_since) / self._config.palm_hold_s)
        if self.palm_progress < 1.0:
            return False
        self._palm_armed, self._palm_since, self.palm_progress = False, None, 0.0
        return True
