"""Tests for hand measurement, pinch detection and the gesture state machine."""

import math
from dataclasses import replace

import pytest

from config import PROJECT_ROOT, load_config
from input.gestures import Action, Event, GestureMachine, HandPose, Phase, measure_pose
from tracking.hands import Hand

DT = 1 / 30
CONFIG = load_config(PROJECT_ROOT / "config.yaml").gestures
STRAIGHT, BENT, CURLED = 1.3, 1.0, 0.65

POINTING = HandPose(
    index_pinch=0.9,
    middle_pinch=0.8,
    extension=(STRAIGHT, BENT, CURLED, CURLED),
    spread=0.9,
    knuckle=(5.0, 3.0),
    two_finger_y=0.4,
    size=1.0,
)
PINCHED = replace(POINTING, index_pinch=0.15, middle_pinch=0.5, extension=(BENT, BENT, BENT, BENT))
MIDDLE_PINCHED = replace(PINCHED, index_pinch=0.5, middle_pinch=0.15)
TWO_FINGERS = replace(POINTING, extension=(STRAIGHT, STRAIGHT, CURLED, CURLED))
PALM = replace(POINTING, extension=(STRAIGHT,) * 4, spread=1.0)


class Player:
    """Feeds poses at 30 fps and collects the resulting events."""

    def __init__(self) -> None:
        self.machine = GestureMachine(CONFIG)
        self.t = 100.0
        self.events: list[Event] = []

    def hold(self, pose: HandPose | None, seconds: float) -> "Player":
        for _ in range(max(1, round(seconds / DT))):
            self.events += self.machine.update(pose, self.t)
            self.t += DT
        return self

    def blend(self, a: HandPose, b: HandPose, seconds: float) -> "Player":
        """Move the pinch distances smoothly from one pose to another."""
        steps = max(1, round(seconds / DT))
        for i in range(1, steps + 1):
            k = i / steps
            mix = replace(
                b,
                index_pinch=a.index_pinch + k * (b.index_pinch - a.index_pinch),
                middle_pinch=a.middle_pinch + k * (b.middle_pinch - a.middle_pinch),
            )
            self.hold(mix, DT)
        return self

    @property
    def actions(self) -> list[Action]:
        return [e.action for e in self.events]


def shifted(pose: HandPose, dx: float) -> HandPose:
    return replace(pose, knuckle=(pose.knuckle[0] + dx, pose.knuckle[1]))


# --- Clicks --------------------------------------------------------------------------------


@pytest.mark.parametrize("closing_time", [0.1, 0.25, 0.5, 1.0])
def test_one_pinch_is_one_click_at_any_speed(closing_time: float) -> None:
    player = Player().hold(POINTING, 1)
    player.blend(POINTING, PINCHED, closing_time).hold(PINCHED, 0.2)
    assert player.actions == []
    player.blend(PINCHED, POINTING, 0.15).hold(POINTING, 0.5)
    assert player.actions == [Action.CLICK]
    assert player.machine.phase is Phase.POINT


def test_cursor_freezes_before_the_fingers_touch_and_rewinds_to_the_start() -> None:
    player = Player().hold(POINTING, 1)
    began = player.t
    player.blend(POINTING, PINCHED, 0.25)
    frozen_at = player.machine.frozen_since
    assert player.machine.cursor_frozen
    assert frozen_at == pytest.approx(began, abs=2 * DT)

    player = Player().hold(POINTING, 1)
    halfway = replace(POINTING, index_pinch=0.5)
    player.blend(POINTING, halfway, 0.13)
    assert player.machine.phase is Phase.CLOSING


def test_aborted_pinch_unfreezes_without_a_click() -> None:
    player = Player().hold(POINTING, 1)
    almost = replace(POINTING, index_pinch=0.45)
    player.blend(POINTING, almost, 0.12).blend(almost, POINTING, 0.12).hold(POINTING, 0.7)
    assert player.actions == []
    assert not player.machine.cursor_frozen


def test_hysteresis_ignores_flicker_around_the_close_threshold() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, PINCHED, 0.2)
    for i in range(30):
        wobble = CONFIG.pinch_close + (0.1 if i % 2 else -0.1)
        player.hold(replace(PINCHED, index_pinch=wobble), DT)
    player.blend(PINCHED, POINTING, 0.15).hold(POINTING, 0.5)
    assert player.actions == [Action.CLICK]


def test_single_frame_glitch_is_not_a_pinch() -> None:
    player = Player().hold(POINTING, 1).hold(PINCHED, DT).hold(POINTING, 1)
    assert player.actions == []


def test_two_pinches_are_two_clicks_with_the_cursor_frozen_between() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, PINCHED, 0.1).hold(PINCHED, 0.1)
    half_open = replace(PINCHED, index_pinch=0.7)
    player.blend(PINCHED, half_open, 0.1)
    assert player.machine.cursor_frozen
    player.blend(half_open, PINCHED, 0.1).hold(PINCHED, 0.1).blend(PINCHED, POINTING, 0.1)
    player.hold(POINTING, 0.3)
    assert player.actions == [Action.CLICK, Action.CLICK]


def test_middle_pinch_is_one_right_click() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, MIDDLE_PINCHED, 0.2)
    player.hold(MIDDLE_PINCHED, 1).blend(MIDDLE_PINCHED, POINTING, 0.2).hold(POINTING, 0.5)
    assert player.actions == [Action.RIGHT_CLICK]


@pytest.mark.parametrize(
    ("index", "middle", "expected"), [(0.10, 0.2, Action.CLICK), (0.2, 0.10, Action.RIGHT_CLICK)]
)
def test_when_both_fingers_close_the_nearer_one_wins(
    index: float, middle: float, expected: Action
) -> None:
    both = replace(PINCHED, index_pinch=index, middle_pinch=middle)
    player = Player().hold(POINTING, 1).blend(POINTING, both, 0.2).hold(both, 0.2)
    player.blend(both, POINTING, 0.2).hold(POINTING, 0.5)
    assert player.actions == [expected]


def test_thumb_resting_on_a_curled_middle_finger_is_not_a_right_click() -> None:
    resting = replace(POINTING, middle_pinch=0.1, extension=(STRAIGHT, CURLED, CURLED, CURLED))
    player = Player().hold(POINTING, 0.5).hold(resting, 2)
    assert player.actions == []
    assert player.machine.phase is Phase.POINT


# --- Losing the hand -----------------------------------------------------------------------


def test_hand_that_appears_already_pinched_does_nothing() -> None:
    assert Player().hold(None, 1).hold(PINCHED, 1).actions == []


def test_losing_the_hand_cancels_a_click() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, PINCHED, 0.2).hold(PINCHED, 0.2)
    player.hold(None, 1).hold(POINTING, 1)
    assert player.actions == []


def test_losing_the_hand_ends_a_drag_but_a_short_dropout_does_not() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, PINCHED, 0.2).hold(PINCHED, 0.1)
    player.hold(shifted(PINCHED, 0.5), 0.2).hold(None, 0.1).hold(shifted(PINCHED, 0.6), 0.2)
    assert player.actions == [Action.DRAG_START]
    player.hold(None, 0.5)
    assert player.actions == [Action.DRAG_START, Action.DRAG_END]


# --- Drag, scroll, palm --------------------------------------------------------------------


def test_pinch_and_move_is_a_drag_not_a_click() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, PINCHED, 0.2).hold(PINCHED, 0.3)
    assert player.machine.cursor_frozen
    moved = shifted(PINCHED, CONFIG.drag_threshold * 2)
    player.hold(moved, 0.5)
    assert not player.machine.cursor_frozen
    player.blend(moved, shifted(POINTING, 0.4), 0.2)
    assert player.actions == [Action.DRAG_START, Action.DRAG_END]


def test_change_in_measured_hand_size_is_not_a_drag() -> None:
    player = Player().hold(POINTING, 1).blend(POINTING, PINCHED, 0.2)
    player.hold(replace(PINCHED, size=0.8), 0.3).blend(PINCHED, POINTING, 0.2).hold(POINTING, 0.3)
    assert player.actions == [Action.CLICK]


@pytest.mark.parametrize(("dy", "sign"), [(-0.1, 1), (0.1, -1)])
def test_scroll_follows_vertical_movement(dy: float, sign: int) -> None:
    player = Player().hold(POINTING, 0.5).hold(TWO_FINGERS, 0.3)
    assert player.machine.phase is Phase.SCROLL
    for i in range(1, 21):
        player.hold(replace(TWO_FINGERS, two_finger_y=0.4 + dy * i / 20), DT)
    total = sum(e.amount for e in player.events)
    assert set(player.actions) == {Action.SCROLL}
    assert total == pytest.approx(sign * 0.1 / CONFIG.scroll_notch_distance, abs=0.51)
    player.hold(POINTING, 1)
    assert player.machine.phase is Phase.POINT


def test_scroll_ignores_tremor() -> None:
    player = Player().hold(TWO_FINGERS, 0.5)
    for i in range(90):
        player.hold(replace(TWO_FINGERS, two_finger_y=0.4 + 0.004 * math.sin(i)), DT)
    assert player.events == []


def test_palm_toggles_once_until_released() -> None:
    player = Player().hold(PALM, 0.8)
    assert player.actions == []
    player.hold(PALM, 3)
    assert player.actions == [Action.TOGGLE_PAUSE]
    player.machine.reset()  # As the pipeline does when the state changes
    player.hold(PALM, 2)
    assert len(player.events) == 1
    player.hold(POINTING, 0.3).hold(PALM, 1.2)
    assert len(player.events) == 2


def test_moving_palm_does_not_toggle() -> None:
    player = Player()
    for i in range(90):
        player.hold(shifted(PALM, i * 0.05), DT)
    assert player.actions == []


def test_curled_index_rests_the_cursor() -> None:
    fist = replace(POINTING, extension=(CURLED,) * 4, index_pinch=0.3, middle_pinch=0.3)
    player = Player().hold(POINTING, 1).hold(fist, 1)
    assert player.machine.cursor_frozen
    player.hold(POINTING, 0.2)
    assert not player.machine.cursor_frozen
    assert player.actions == []


# --- Measurement ---------------------------------------------------------------------------


def test_pose_is_independent_of_distance_and_image_shape() -> None:
    points = [(0.1 * (i % 5), 0.05 * i) for i in range(21)]
    world = tuple((x, y, 0.0) for x, y in points)

    def pose(scale: float, aspect: float) -> HandPose:
        landmarks = tuple((x * scale / aspect, y * scale) for x, y in points)
        return measure_pose(Hand(landmarks, world), aspect, CONFIG.palm_width_scale)

    near, far = pose(0.8, 16 / 9), pose(0.2, 4 / 3)
    assert near.index_pinch == pytest.approx(far.index_pinch)
    assert near.middle_pinch == pytest.approx(far.middle_pinch)
    assert near.spread == pytest.approx(far.spread)
