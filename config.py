"""Typed, strict loading of ``config.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised when the configuration file is invalid."""


@dataclass(frozen=True)
class CameraConfig:
    index: int
    backend: str
    width: int
    height: int
    fps: int
    fourcc: str
    mirror: bool
    max_read_failures: int
    reopen_delay_s: float


@dataclass(frozen=True)
class TrackingConfig:
    model_path: str
    min_detection_confidence: float
    min_presence_confidence: float
    min_tracking_confidence: float
    hand_lost_reset_s: float


@dataclass(frozen=True)
class FilterConfig:
    min_cutoff: float
    beta: float
    d_cutoff: float


@dataclass(frozen=True)
class MappingConfig:
    mode: str
    default_box: list
    calibration_file: str
    recenter_distance: float
    history_s: float
    relative_min_gain: float
    relative_max_gain: float
    relative_slow_speed: float
    relative_fast_speed: float


@dataclass(frozen=True)
class GestureConfig:
    pinch_close: float
    pinch_open: float
    confirm_frames: int
    freeze_speed: float
    freeze_below: float
    freeze_window_s: float
    freeze_timeout_s: float
    onset_window_s: float
    onset_margin: float
    settle_s: float
    drag_threshold: float
    double_click_s: float
    double_click_radius: float
    hand_lost_s: float
    palm_width_scale: float
    finger_extended_above: float
    finger_curled_below: float
    scroll_confirm_s: float
    scroll_notch_distance: float
    scroll_step_notches: float
    scroll_natural: bool
    palm_hold_s: float
    palm_min_thumb: float
    palm_min_spread: float
    palm_max_move: float


@dataclass(frozen=True)
class CalibrationConfig:
    start_delay_s: float
    dwell_s: float
    dwell_radius: float
    min_corner_distance: float
    min_area: float


@dataclass(frozen=True)
class HotkeyConfig:
    kill: str
    pause: str
    calibrate: str
    mode: str


@dataclass(frozen=True)
class DrumsConfig:
    volume: float
    sound_kit: str
    samples_folder: str
    min_speed: float
    full_speed: float
    min_strength: float
    lookahead_s: float
    rearm_speed: float
    max_jump: float
    hand_lost_s: float
    glow_s: float
    pads: list


@dataclass(frozen=True)
class BodyDrumsConfig:
    model_path: str
    window_width: int
    left_handed: bool
    min_visibility: float
    fit_hold_s: float
    fit_tolerance: float
    max_shoulder_width: float
    refit_hold_s: float
    stick_length: float
    stop_ratio: float
    hand_min_speed: float
    hand_full_speed: float
    hand_min_travel: float
    foot_min_speed: float
    foot_full_speed: float
    foot_min_travel: float
    min_strength: float
    min_gap_s: float
    lost_s: float
    hit_radius: float
    kick_foot_sound: str
    other_foot_sound: str
    kit: list


@dataclass(frozen=True)
class UiConfig:
    debug_view: bool
    width: int
    topmost: bool
    action_display_s: float


@dataclass(frozen=True)
class PerfConfig:
    window: int
    log_interval_s: float
    log_file: str
    target_latency_ms: float
    target_fps: float


@dataclass(frozen=True)
class Config:
    """All settings; one attribute per section of ``config.yaml``."""

    camera: CameraConfig
    tracking: TrackingConfig
    filter: FilterConfig
    mapping: MappingConfig
    gestures: GestureConfig
    calibration: CalibrationConfig
    hotkeys: HotkeyConfig
    drums: DrumsConfig
    body_drums: BodyDrumsConfig
    ui: UiConfig
    perf: PerfConfig


def _build(cls: type[T], data: Any, path: str) -> T:
    """Recursively build dataclass ``cls`` from ``data``, rejecting bad keys and types."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a section, got {data!r}")
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    if names != set(data):
        unknown, missing = sorted(set(data) - names), sorted(names - set(data))
        raise ConfigError(f"{path or 'config'}: unknown keys {unknown}, missing keys {missing}")
    values: dict[str, Any] = {}
    for name, expected in get_type_hints(cls).items():
        value, where = data[name], f"{path}.{name}".lstrip(".")
        if is_dataclass(expected):
            value = _build(expected, value, where)
        elif expected is float and type(value) is int:
            value = float(value)
        elif type(value) is not expected:
            raise ConfigError(f"{where}: expected {expected.__name__}, got {value!r}")
        values[name] = value
    return cls(**values)


def load_config(path: Path) -> Config:
    """Read and validate the YAML file at ``path``."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    return _build(Config, data, "")


def resolve(path: str) -> Path:
    """Resolve a config path relative to the project folder."""
    return PROJECT_ROOT / path
