"""Tests for the One Euro filter."""

import math
import random

import pytest

from input.filters import OneEuroFilter

DT = 1 / 30


def run(filt: OneEuroFilter, samples: list[tuple[float, ...]]) -> list[tuple[float, ...]]:
    return [filt(x, i * DT) for i, x in enumerate(samples)]


def test_first_sample_passes_through() -> None:
    assert OneEuroFilter(1.0, 0.0, 1.0)((0.3, 0.7), 5.0) == (0.3, 0.7)


def test_constant_input_is_unchanged() -> None:
    assert run(OneEuroFilter(1.0, 8.0, 1.0), [(0.4, 0.6)] * 50)[-1] == pytest.approx((0.4, 0.6))


def test_matches_low_pass_formula_when_beta_is_zero() -> None:
    filt = OneEuroFilter(min_cutoff=2.0, beta=0.0, d_cutoff=1.0)
    filt((0.0,), 0.0)
    r = 2 * math.pi * 2.0 * DT
    assert filt((1.0,), DT)[0] == pytest.approx(r / (r + 1))


def test_reduces_jitter_when_still() -> None:
    rng = random.Random(1)
    noisy = [(0.5 + rng.gauss(0, 0.003),) for _ in range(600)]
    smooth = run(OneEuroFilter(1.0, 8.0, 1.0), noisy)

    def spread(values: list[tuple[float, ...]]) -> float:
        return math.sqrt(sum((v[0] - 0.5) ** 2 for v in values[60:]) / len(values[60:]))

    assert spread(smooth) < 0.5 * spread(noisy)


def test_higher_beta_reduces_lag_when_moving() -> None:
    ramp = [(i * DT,) for i in range(30)]
    slow = run(OneEuroFilter(1.0, 0.0, 1.0), ramp)[-1][0]
    fast = run(OneEuroFilter(1.0, 8.0, 1.0), ramp)[-1][0]
    assert slow < fast < ramp[-1][0]


def test_diagonal_motion_stays_on_the_diagonal() -> None:
    for x, y in run(OneEuroFilter(1.0, 8.0, 1.0), [(i * 0.01, i * 0.02) for i in range(40)]):
        assert y == pytest.approx(2 * x)


def test_duplicate_timestamp_returns_previous_output() -> None:
    filt = OneEuroFilter(1.0, 8.0, 1.0)
    filt((0.0,), 1.0)
    assert filt((1.0,), 1.0) == (0.0,)


def test_reset_forgets_history() -> None:
    filt = OneEuroFilter(1.0, 8.0, 1.0)
    run(filt, [(0.0,)] * 10)
    filt.reset()
    assert filt((1.0,), 10.0) == (1.0,)


@pytest.mark.parametrize("args", [(0, 1, 1), (1, -1, 1), (1, 1, 0)])
def test_rejects_invalid_parameters(args: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        OneEuroFilter(*args)
