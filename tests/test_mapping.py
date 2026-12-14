"""Tests for region-to-screen mapping and calibration storage."""

from pathlib import Path

import pytest

from input.mapping import (
    UNIT_SQUARE,
    AbsoluteMapper,
    box_corners,
    check_corners,
    load_calibration,
    save_calibration,
    to_pixels,
)

BOX = box_corners([0.2, 0.1, 0.8, 0.6])
TILTED = [(0.22, 0.12), (0.81, 0.18), (0.74, 0.63), (0.27, 0.55)]


@pytest.mark.parametrize("corners", [BOX, TILTED])
def test_corners_map_to_screen_corners(corners: list[tuple[float, float]]) -> None:
    mapper = AbsoluteMapper(corners)
    for corner, expected in zip(corners, UNIT_SQUARE, strict=True):
        assert mapper(corner) == pytest.approx(expected, abs=1e-5)


def test_centre_of_box_maps_to_centre_of_screen() -> None:
    assert AbsoluteMapper(BOX)((0.5, 0.35)) == pytest.approx((0.5, 0.5), abs=1e-5)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((0.0, 0.35), (0.0, 0.5)),
        ((1.0, 0.35), (1.0, 0.5)),
        ((0.5, -0.5), (0.5, 0.0)),
        ((0.9, 0.9), (1.0, 1.0)),
    ],
)
def test_points_outside_slide_along_the_edge(
    point: tuple[float, float], expected: tuple[float, float]
) -> None:
    assert AbsoluteMapper(BOX)(point) == pytest.approx(expected, abs=1e-5)


def test_output_is_always_on_screen() -> None:
    mapper = AbsoluteMapper(TILTED)
    for i in range(-10, 21):
        for j in range(-10, 21):
            u, v = mapper((i / 10, j / 10))
            assert 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0


def test_to_pixels_covers_first_and_last_pixel() -> None:
    assert to_pixels((0.0, 0.0), (1920, 1080)) == (0, 0)
    assert to_pixels((1.0, 1.0), (1920, 1080)) == (1919, 1079)


@pytest.mark.parametrize(
    "corners",
    [
        [BOX[1], BOX[0], BOX[3], BOX[2]],  # left and right swapped
        [BOX[0], BOX[2], BOX[1], BOX[3]],  # crossed
        [(0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.5, 0.1)],  # all on one line
        BOX[:3],
    ],
)
def test_bad_corner_layouts_are_rejected(corners: list[tuple[float, float]]) -> None:
    assert check_corners(corners, min_area=0.0)
    with pytest.raises(ValueError):
        AbsoluteMapper(corners)


def test_small_region_is_rejected() -> None:
    small = box_corners([0.4, 0.4, 0.5, 0.5])
    assert "too small" in (check_corners(small, min_area=0.03) or "")


def test_calibration_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "data" / "calibration.json"
    save_calibration(path, TILTED, mirrored=True)
    assert load_calibration(path, mirrored=True, min_area=0.03) == TILTED


def test_unusable_calibration_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    assert load_calibration(path, mirrored=True, min_area=0.03) is None
    save_calibration(path, TILTED, mirrored=False)
    assert load_calibration(path, mirrored=True, min_area=0.03) is None
    for broken in ("not json", "[]", '{"corners": [[0, 0]], "mirrored": true}'):
        path.write_text(broken, encoding="utf-8")
        assert load_calibration(path, mirrored=True, min_area=0.03) is None
