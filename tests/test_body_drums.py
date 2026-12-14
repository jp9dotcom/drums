"""Tests for the full-body drum kit with a simulated player."""

import math
import random
from dataclasses import replace

import pytest

from config import PROJECT_ROOT, load_config
from drums.body_kit import BodyDrummer, BodyHit, load_drums
from tracking.body import ELBOWS, KNUCKLES, NOSE, SHOULDERS, TOES, WRISTS, Body, Point

DT = 1 / 30
CONFIG = load_config(PROJECT_ROOT / "config.yaml").body_drums
KIT = {d.sound: d for d in load_drums(CONFIG.kit, left_handed=False)}
CENTRE, WIDTH = (0.9, 0.35), 0.18  # Shoulder centre and width in image heights
REST: Point = (0.0, 1.6)  # Below the kit, like hands in the lap


class Player:
    """Moves stick tips and toes given in shoulder widths, as seen in a mirrored picture."""

    def __init__(self, config=CONFIG, noise: float = 0.0, scale: float = 1.0) -> None:
        self.drummer = BodyDrummer(config, mirrored=True)
        self.t = 50.0
        self.hits: list[BodyHit] = []
        self.sticks = [REST, REST]  # Index 0 is drawn on the right: the player's right hand
        self.toes = [0.0, 0.0]  # Height lifted above the floor
        self.visible = [0.99] * 33
        self.noise, self.scale, self.random = noise, scale, random.Random(3)

    def frame(self) -> None:
        def place(x: float, y: float) -> Point:
            shake = (self.random.gauss(0, self.noise), self.random.gauss(0, self.noise))
            width = WIDTH * self.scale
            return CENTRE[0] + x * width + shake[0], CENTRE[1] + y * width + shake[1]

        points = [place(0, 0)] * 33
        points[NOSE] = place(0, -0.6)
        for side, x in ((0, 0.5), (1, -0.5)):
            points[SHOULDERS[side]] = place(x, 0)
            tip = self.sticks[side]
            # Elbow straight above the hand, so that the stick continues to the wanted tip.
            hand_y = tip[1] - 0.3
            points[KNUCKLES[side]] = points[WRISTS[side]] = place(tip[0], hand_y)
            points[ELBOWS[side]] = place(tip[0], hand_y - 0.3 / CONFIG.stick_length)
            points[TOES[side]] = place(x, 2.6 - self.toes[side])
        self.hits += self.drummer.update(Body(tuple(points), tuple(self.visible)), self.t)
        self.t += DT

    def wait(self, seconds: float) -> "Player":
        for _ in range(round(seconds / DT)):
            self.frame()
        return self

    def move(self, side: int, target: Point, seconds: float) -> None:
        start, steps = self.sticks[side], max(1, round(seconds / DT))
        for i in range(1, steps + 1):
            k = (1 - math.cos(math.pi * i / steps)) / 2
            self.sticks[side] = tuple(a + k * (b - a) for a, b in zip(start, target, strict=True))
            self.frame()

    def strike(self, side: int, sound: str, seconds: float = 0.13, height: float = 0.7) -> None:
        drum = KIT[sound]
        self.move(side, (drum.x, drum.y - height), 0.4)
        self.move(side, (drum.x, drum.y), seconds)
        self.move(side, (drum.x, drum.y - height), 0.25)

    def tap(self, side: int, lift: float = 0.25) -> None:
        for height in (lift / 2, lift, lift, lift / 2, 0.0, 0.0, 0.0):
            self.toes[side] = height
            self.frame()

    @property
    def sounds(self) -> list[str]:
        return [h.sound for h in self.hits]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("sound", KIT)
def test_each_strike_plays_only_the_drum_it_lands_on(side: int, sound: str) -> None:
    player = Player().wait(3)
    for _ in range(3):
        player.strike(side, sound)
    assert player.sounds == [sound] * 3


def test_reaching_past_a_cymbal_does_not_play_it() -> None:
    player = Player().wait(3)
    player.strike(1, "hihat", seconds=0.2, height=KIT["hihat"].y - KIT["crash"].y + 0.3)
    assert player.sounds == ["hihat"]


def test_feet_play_kick_and_hihat() -> None:
    player = Player().wait(3)
    for _ in range(4):
        player.tap(0)
    assert player.sounds == [CONFIG.kick_foot_sound] * 4
    player.tap(1)
    assert player.sounds[4:] == [CONFIG.other_foot_sound]


def test_left_handed_kit_swaps_sides() -> None:
    player = Player(replace(CONFIG, left_handed=True)).wait(3)
    player.tap(1)
    assert player.sounds == [CONFIG.kick_foot_sound]
    xs = {d.sound: d.x for d in player.drummer.drums}
    assert xs["hihat"] == -KIT["hihat"].x


def test_hands_and_foot_together() -> None:
    player = Player().wait(3)
    player.sticks = [(KIT["hihat"].x, 0.0), (KIT["snare"].x, 0.4)]
    player.wait(0.5)
    player.hits.clear()
    start = list(player.sticks)
    ends = [(KIT["hihat"].x, KIT["hihat"].y), (KIT["snare"].x, KIT["snare"].y)]
    for i, k in enumerate((0.1, 0.5, 0.9, 1.0, 1.0, 1.0)):
        player.sticks = [
            (a[0], a[1] + k * (b[1] - a[1])) for a, b in zip(start, ends, strict=True)
        ]
        player.toes[0] = (0.12, 0.25, 0.12, 0.0, 0.0, 0.0)[i]
        player.frame()
    assert sorted(player.sounds) == sorted(["hihat", "snare", CONFIG.kick_foot_sound])


def test_sitting_still_with_tracking_noise_is_silent() -> None:
    player = Player(noise=0.0015).wait(30)
    assert player.drummer.fitter.placement is not None
    assert player.hits == []


def test_slow_movement_is_silent() -> None:
    player = Player().wait(3)
    player.move(0, (KIT["tom"].x, -0.5), 1.0)
    player.move(0, (KIT["tom"].x, KIT["tom"].y), 1.5)
    assert player.hits == []


def test_harder_strikes_are_louder() -> None:
    player = Player().wait(3)
    player.strike(0, "snare", seconds=0.3)
    player.strike(0, "snare", seconds=0.1)
    soft, loud = (h.strength for h in player.hits)
    assert CONFIG.min_strength <= soft < loud <= 1


@pytest.mark.parametrize("scale", [0.6, 1.2])
def test_kit_adapts_to_distance_from_the_camera(scale: float) -> None:
    player = Player(scale=scale).wait(3)
    player.strike(0, "floor_tom")
    player.tap(0)
    assert player.sounds == ["floor_tom", CONFIG.kick_foot_sound]


def test_raising_both_hands_places_the_kit_again() -> None:
    player = Player().wait(3)
    first = player.drummer.fitter.placement
    player.scale = 1.3
    player.sticks = [(0.6, -1.5), (-0.6, -1.5)]
    player.wait(CONFIG.refit_hold_s + 0.3)
    assert player.drummer.fitter.placement is None
    player.sticks = [REST, REST]
    player.wait(3)
    second = player.drummer.fitter.placement
    assert second is not None and first is not None
    assert second.scale == pytest.approx(1.3 * first.scale, rel=0.01)


def test_kit_is_not_placed_when_too_close() -> None:
    player = Player(scale=2.0).wait(3)
    assert player.drummer.fitter.placement is None
    assert player.drummer.fitter.too_close
    player.scale = 1.0
    player.wait(3)
    assert player.drummer.fitter.placement is not None
    assert not player.drummer.fitter.too_close


def test_hidden_foot_is_reported_and_silent() -> None:
    player = Player()
    for side in (0, 1):
        player.visible[TOES[side]] = 0.1
    player.wait(3)
    player.tap(0)
    assert not player.drummer.feet_visible
    assert player.hits == []


def test_bad_kit_is_rejected() -> None:
    good = {"sound": "ride", "x": 0.0, "y": 0.0, "size": 0.4}
    for bad in ({"sound": "cowbell"}, {"size": 0}, {"colour": "red"}):
        with pytest.raises(ValueError):
            load_drums([{**good, **bad}], left_handed=False)
