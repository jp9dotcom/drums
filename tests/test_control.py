"""Tests for calibration dwell, hotkey parsing, the mailbox and config loading."""

from pathlib import Path

import numpy as np
import pytest

from config import PROJECT_ROOT, CalibrationConfig, ConfigError, load_config
from input.calibration import CornerCalibrator
from input.hotkeys import parse_hotkey
from input.mapping import Point, box_corners
from latest import Latest

DT = 1 / 30
CORNERS = box_corners([0.2, 0.1, 0.8, 0.6])
CALIBRATION = CalibrationConfig(
    start_delay_s=0.5, dwell_s=1.0, dwell_radius=0.02, min_corner_distance=0.1, min_area=0.03
)


def hold(calibrator: CornerCalibrator, tip: Point | None, start: float, seconds: float) -> float:
    """Feed the same fingertip position for a while; returns the end time."""
    for _ in range(round(seconds / DT)):
        calibrator.update(tip, start)
        start += DT
    return start


# --- Calibration ---------------------------------------------------------------------------


def test_calibration_records_four_corners() -> None:
    calibrator, t = CornerCalibrator(CALIBRATION, 0.0), 0.5
    for corner in CORNERS:
        t = hold(calibrator, corner, t, 1.2)
    assert calibrator.done
    assert np.allclose(calibrator.corners, CORNERS)


def test_calibration_waits_for_start_delay_and_stillness() -> None:
    calibrator = CornerCalibrator(CALIBRATION, 0.0)
    hold(calibrator, CORNERS[0], 0.0, 0.4)
    assert calibrator.progress == 0.0
    for i in range(90):  # Steady sweep: never still
        calibrator.update((0.1 + i * 0.008, 0.3), 1.0 + i * DT)
    assert calibrator.corners == []


def test_losing_the_hand_restarts_the_dwell() -> None:
    calibrator = CornerCalibrator(CALIBRATION, 0.0)
    t = hold(calibrator, CORNERS[0], 0.5, 0.8)
    t = hold(calibrator, None, t, 0.1)
    hold(calibrator, CORNERS[0], t, 0.8)
    assert calibrator.corners == []


def test_staying_on_a_corner_does_not_record_it_twice() -> None:
    calibrator = CornerCalibrator(CALIBRATION, 0.0)
    hold(calibrator, CORNERS[0], 0.5, 5.0)
    assert len(calibrator.corners) == 1


def test_wrong_corner_order_asks_to_try_again() -> None:
    calibrator, t = CornerCalibrator(CALIBRATION, 0.0), 0.5
    for i in (1, 0, 3, 2):
        t = hold(calibrator, CORNERS[i], t, 1.2)
    assert not calibrator.done
    assert calibrator.message.startswith("Try again")


# --- Small helpers -------------------------------------------------------------------------


def test_parse_hotkey() -> None:
    assert parse_hotkey("ctrl+alt+q") == (0x3, ord("Q"))
    for bad in ("q", "ctrl+alt+", "hyper+q", "ctrl+f12"):
        with pytest.raises(ValueError):
            parse_hotkey(bad)


def test_latest_skips_stale_values() -> None:
    box: Latest[str] = Latest()
    assert box.get_newer(0, timeout=0.0) == (0, None)
    box.put("old")
    box.put("new")
    seen, value = box.get_newer(0, timeout=0.0)
    assert value == "new"
    assert box.get_newer(seen, timeout=0.0) == (seen, None)


def test_config_rejects_typos_and_wrong_types(tmp_path: Path) -> None:
    text = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")
    path = tmp_path / "config.yaml"
    for old, new in (("min_cutoff:", "min_cutof:"), ("beta:", "beta: fast #")):
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(path)
