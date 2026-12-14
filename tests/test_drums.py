"""Tests for drum strike detection, sounds and mixing."""

import numpy as np
import pytest

from config import PROJECT_ROOT, load_config
from drums.kit import Hit, Point, StrikeDetector, load_pads
from drums.mixer import Mixer
from drums.synth import SOUNDS, render

DT = 1 / 30
CONFIG = load_config(PROJECT_ROOT / "config.yaml").drums
PADS = load_pads(CONFIG.pads)


def middle(index: int) -> float:
    return (PADS[index].left + PADS[index].right) / 2


def stroke(index: int, speed: float = 2.0, reach: float = 0.12) -> list[Point]:
    """Down through a pad and back up again."""
    surface = PADS[index].surface
    steps = max(2, round(2 * reach / speed / DT))
    down = [(middle(index), surface - reach + 2 * reach * i / steps) for i in range(steps + 1)]
    return down + down[::-1]


def play(*frames: list[Point]) -> list[Hit]:
    detector = StrikeDetector(PADS, CONFIG)
    return [hit for i, tips in enumerate(frames) for hit in detector.update(tips, i * DT)]


@pytest.mark.parametrize("index", range(len(PADS)))
def test_each_stroke_is_one_hit_on_the_right_pad(index: int) -> None:
    hits = play(*[[tip] for tip in stroke(index) * 4])
    assert [h.pad for h in hits] == [PADS[index]] * 4


def test_slow_movement_and_moving_up_are_silent() -> None:
    assert play(*[[tip] for tip in stroke(0, speed=CONFIG.min_speed * 0.7)]) == []
    assert play(*[[tip] for tip in stroke(0)[len(stroke(0)) // 2 :]]) == []


def test_faster_strokes_are_louder() -> None:
    soft, loud = (play(*[[tip] for tip in stroke(0, speed=s)])[0].strength for s in (1.2, 3.0))
    assert CONFIG.min_strength <= soft < loud <= 1


def test_two_hands_play_together_even_if_their_order_swaps() -> None:
    frames = []
    for i, (a, b) in enumerate(zip(stroke(0), stroke(0), strict=True)):
        other = (middle(4), b[1] - PADS[0].surface + PADS[4].surface)
        frames.append([a, other] if i % 2 else [other, a])
    assert {h.pad for h in play(*frames)} == {PADS[0], PADS[4]}
    assert len(play(*frames)) == 2


def test_hit_is_found_when_tracking_drops_during_the_stroke() -> None:
    x, surface = middle(2), PADS[2].surface
    assert len(play([(x, surface - 0.1)], [], [], [(x, surface + 0.1)])) == 1


def test_hand_appearing_below_a_surface_is_silent() -> None:
    assert play([], [(middle(2), 0.95)], [(middle(2), 0.96)]) == []


@pytest.mark.parametrize("name", SOUNDS)
def test_sounds_are_clean(name: str) -> None:
    sound = render(name, 48000)
    assert np.isfinite(sound).all()
    assert np.abs(sound).max() == pytest.approx(1)
    assert abs(sound[-1]) < 1e-3


def test_mixer_overlaps_sounds_and_never_clips() -> None:
    mixer = Mixer(volume=1.0)
    for _ in range(8):
        mixer.play(np.ones((100, 1), np.float32), 1.0)
    blocks = [mixer.mix(64) for _ in range(3)]
    assert 0.99 < blocks[0].max() <= 1
    assert blocks[1][36:].max() == 0  # Ended in the middle of the second block
    assert blocks[2].max() == 0


def test_bad_pads_are_rejected() -> None:
    good = {"sound": "kick", "left": 0.1, "right": 0.2, "surface": 0.5}
    for bad in ({"sound": "cowbell"}, {"left": 0.3}, {"surface": 1.5}, {"colour": "red"}):
        with pytest.raises(ValueError):
            load_pads([{**good, **bad}])
