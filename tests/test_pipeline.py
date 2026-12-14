"""Tests for the pointer, the mouse safety gate and the pipeline with a simulated hand."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from capture.camera import CameraThread, Frame
from config import PROJECT_ROOT, Config, load_config
from input.mapping import AbsoluteMapper, Point, box_corners
from input.mouse import SafeMouse
from input.pointer import RELATIVE, Pointer, acceleration_gain
from pipeline import Pipeline, State
from tracking.hands import Hand

DT = 1 / 30
SCREEN = (1920, 1080)
BOX = box_corners([0.25, 0.15, 0.75, 0.60])
CENTRE: Point = (0.5, 0.375)
IMAGE = np.zeros((9, 16, 3), np.uint8)


class FakeMouse:
    """Records actions instead of touching the real mouse."""

    def __init__(self) -> None:
        self.at = (100, 100)
        self.log: list[tuple[str, tuple[int, int]]] = []

    def position(self) -> tuple[int, int]:
        return self.at

    def move_to(self, x: int, y: int) -> None:
        self.at = (x, y)

    def press(self) -> None:
        self.log.append(("press", self.at))

    def release(self) -> None:
        self.log.append(("release", self.at))

    def click(self, right: bool) -> None:
        self.log.append(("right" if right else "left", self.at))

    def scroll(self, notches: float) -> None:
        self.log.append(("scroll", self.at))


def make_hand(knuckle: Point, pinch: float = 0.0) -> Hand:
    """A pointing hand. ``pinch`` 0..1 moves the index tip down to the thumb, as a real one does."""
    x, y = knuckle
    points = [(x, y + 0.02)] * 21
    points[0], points[9], points[5], points[17] = (x, y + 0.2), (x, y), (x, y), (x + 0.04, y)
    points[4] = (x - 0.03, y - 0.01)
    open_tip = (x, y - 0.18)
    points[8] = tuple(a + pinch * (b - a) for a, b in zip(open_tip, points[4], strict=True))
    points[12] = (x + 0.03, y + 0.1)
    world = [(0.0, 0.0, 0.0)] * 21
    for tip, reach in ((8, 1.3 - 0.3 * pinch), (12, 1.0), (16, 0.7), (20, 0.7)):
        world[tip - 2], world[tip] = (0.0, 1.0, 0.0), (0.0, reach, 0.0)
    return Hand(tuple(points), tuple(world))


class Rig:
    """A pipeline driven frame by frame, without camera, model or real mouse."""

    def __init__(self, config: Config) -> None:
        self.mouse = FakeMouse()
        camera = CameraThread(config.camera, config.perf.window)  # Never started
        self.pipeline = Pipeline(config, camera, SafeMouse(self.mouse), SCREEN)
        self.t = 100.0

    def feed(self, hand: Hand | None, seconds: float = DT) -> None:
        for _ in range(max(1, round(seconds / DT))):
            self.pipeline.process(Frame(IMAGE, self.t), hand)
            self.t += DT

    def pinch(self, knuckle: Point, start: float, end: float, seconds: float) -> None:
        steps = round(seconds / DT)
        for i in range(1, steps + 1):
            self.feed(make_hand(knuckle, start + (end - start) * i / steps))


@pytest.fixture
def config(tmp_path: Path) -> Config:
    real = load_config(PROJECT_ROOT / "config.yaml")
    return replace(
        real,
        mapping=replace(
            real.mapping, mode="absolute", calibration_file=str(tmp_path / "calibration.json")
        ),
    )


@pytest.fixture
def rig(config: Config) -> Rig:
    rig = Rig(config)
    rig.pipeline.toggle_pause()
    return rig


KNUCKLE: Point = (0.5, 0.55)


# --- The click freeze ----------------------------------------------------------------------


@pytest.mark.parametrize("speed", [0.1, 0.25, 0.5])
def test_click_lands_where_the_cursor_rested(rig: Rig, speed: float) -> None:
    rig.feed(make_hand(KNUCKLE), 1)
    rested = rig.mouse.at
    rig.pinch(KNUCKLE, 0, 1, speed)
    rig.feed(make_hand(KNUCKLE, 1), 0.1)
    assert rig.mouse.at == pytest.approx(rested, abs=5)  # Pixels
    rig.pinch(KNUCKLE, 1, 0, 0.2)
    rig.feed(make_hand(KNUCKLE), 0.5)
    ((button, clicked),) = rig.mouse.log
    assert button == "left"
    assert clicked == pytest.approx(rested, abs=5)
    assert rig.mouse.at == pytest.approx(rested, abs=15)  # No jump afterwards either


def test_drag_starts_at_the_resting_point_and_drops_without_a_jump(rig: Rig) -> None:
    rig.feed(make_hand(KNUCKLE), 1)
    rested = rig.mouse.at
    rig.pinch(KNUCKLE, 0, 1, 0.2)
    for i in range(1, 31):
        rig.feed(make_hand((KNUCKLE[0] + 0.1 * i / 30, KNUCKLE[1]), 1))
    end = (KNUCKLE[0] + 0.1, KNUCKLE[1])
    rig.feed(make_hand(end, 1), 1)
    before_drop = rig.mouse.at
    rig.pinch(end, 1, 0, 0.2)
    (press, start), (release, stop) = rig.mouse.log
    assert (press, release) == ("press", "release")
    assert start == rested
    assert stop == pytest.approx(before_drop, abs=2)
    assert stop[0] - start[0] > 200


def test_double_click_lands_on_one_spot(rig: Rig) -> None:
    rig.feed(make_hand(KNUCKLE), 1)
    for _ in range(2):
        rig.pinch(KNUCKLE, 0, 1, 0.1)
        rig.feed(make_hand(KNUCKLE, 1), 0.07)
        rig.pinch(KNUCKLE, 1, 0, 0.1)
    rig.feed(make_hand(KNUCKLE), 0.3)
    (first, a), (second, b) = rig.mouse.log
    assert (first, second) == ("left", "left")
    assert a == b


# --- Safety --------------------------------------------------------------------------------


def test_nothing_happens_while_paused(config: Config) -> None:
    rig = Rig(config)
    rig.feed(make_hand(KNUCKLE), 1)
    rig.pinch(KNUCKLE, 0, 1, 0.2)
    rig.pinch(KNUCKLE, 1, 0, 0.2)
    assert rig.mouse.at == (100, 100)
    assert rig.mouse.log == []


def start_drag(rig: Rig) -> None:
    rig.feed(make_hand(KNUCKLE), 1)
    rig.pinch(KNUCKLE, 0, 1, 0.2)
    rig.feed(make_hand((KNUCKLE[0] + 0.1, KNUCKLE[1]), 1), 0.3)
    assert [name for name, _ in rig.mouse.log] == ["press"]


def test_pausing_or_losing_the_hand_releases_a_drag(rig: Rig) -> None:
    start_drag(rig)
    rig.feed(None, 0.5)
    assert [name for name, _ in rig.mouse.log] == ["press", "release"]
    rig.mouse.log.clear()
    start_drag(rig)
    rig.pipeline.toggle_pause()
    assert [name for name, _ in rig.mouse.log] == ["press", "release"]


def test_safe_mouse_blocks_everything_after_kill_and_releases_the_button() -> None:
    backend = FakeMouse()
    mouse = SafeMouse(backend)
    assert not mouse.click()
    mouse.set_enabled(True)
    assert mouse.move_to(5, 5) and mouse.press()
    mouse.kill()
    mouse.set_enabled(True)
    assert not (mouse.move_to(9, 9) or mouse.click() or mouse.press() or mouse.scroll(1))
    assert backend.log == [("press", (5, 5)), ("release", (5, 5))]


# --- States --------------------------------------------------------------------------------


def test_calibration_blocks_the_mouse_then_pauses_and_saves(
    config: Config, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pipeline.time.perf_counter", lambda: rig.t)
    rig.pipeline.start_calibration()
    rig.feed(None, 2)
    for x, y in BOX:
        rig.feed(make_hand((x, y + 0.18)), 1.2)
    assert rig.pipeline.state is State.PAUSED
    assert rig.mouse.at == (100, 100)

    reloaded = Rig(config)
    reloaded.pipeline.toggle_pause()
    reloaded.feed(make_hand((BOX[2][0], BOX[2][1] + 0.18)))
    assert reloaded.mouse.at == (1919, 1079)


def test_relative_mode_starts_from_the_real_cursor(rig: Rig) -> None:
    rig.mouse.at = (300, 400)
    rig.pipeline.toggle_mode()
    rig.feed(make_hand(KNUCKLE), 0.5)
    assert rig.mouse.at == pytest.approx((300, 400), abs=1)
    for i in range(1, 16):
        rig.feed(make_hand((KNUCKLE[0] + 0.01 * i, KNUCKLE[1])))
    assert rig.mouse.at[0] > 350
    assert rig.mouse.at[1] == pytest.approx(400, abs=1)


# --- Pointer -------------------------------------------------------------------------------


def test_pointer_continues_from_the_frozen_position_and_recentres_with_movement(
    config: Config,
) -> None:
    pointer = Pointer(AbsoluteMapper(BOX), config.mapping, config.filter)
    pointer.follow(CENTRE, 0.0)
    pointer.freeze(0.0)
    pointer.unfreeze()
    low = (0.5, 0.42)  # Finger is 0.1 screen heights lower than when frozen
    for i in range(30):
        pointer.follow(low, 1 + i * DT)
    assert pointer.position == pytest.approx((0.5, 0.5), abs=1e-4)  # Still hand: no drift
    for i in range(120):
        pointer.follow((0.5 - 0.2 * min(i / 60, 1), 0.42), 2 + i * DT)
    assert pointer.position == pytest.approx(pointer.mapper((0.3, 0.42)), abs=0.02)


def test_acceleration_gain_rises_between_its_limits(config: Config) -> None:
    gains = [acceleration_gain(s / 10, config.mapping) for s in range(20)]
    assert gains == sorted(gains)
    assert gains[0] == config.mapping.relative_min_gain
    assert gains[-1] == config.mapping.relative_max_gain


def test_relative_pointer_moves_further_when_fast(config: Config) -> None:
    def travel(frames: int) -> float:
        mapping = replace(config.mapping, mode=RELATIVE)
        pointer = Pointer(AbsoluteMapper(BOX), mapping, config.filter)
        for i in range(60):
            pointer.follow((0.4 + 0.1 * min(i / frames, 1), 0.5), i * DT)
        return pointer.position[0] - 0.5

    assert travel(5) > 1.5 * travel(40) > 0
