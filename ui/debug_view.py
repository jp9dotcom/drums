"""OpenCV debug window: landmarks, interaction region, state, FPS and latency."""

from __future__ import annotations

import cv2
import numpy as np

from config import Config
from input.gestures import HandPose, Phase
from input.mapping import Point, box_corners
from pipeline import Snapshot, State
from tracking.hands import INDEX_TIP

Colour = tuple[int, int, int]

_WINDOW = "AirTouch debug"
_GREEN, _RED, _AMBER = (90, 220, 90), (80, 80, 240), (40, 190, 250)  # BGR
_WHITE, _GREY, _CYAN = (245, 245, 245), (150, 150, 150), (240, 220, 60)
_STATE_COLOURS = {State.ACTIVE: _GREEN, State.PAUSED: _AMBER, State.CALIBRATING: _CYAN}
_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip


def _text(image: np.ndarray, text: str, at: tuple[int, int], colour: Colour, scale: float = 0.5) -> None:
    """Draw text with a drop shadow so it is readable on any background.

    A thicker outline does not work: in OpenCV 5 thickness also changes the text width.
    """
    for tint, offset in (((0, 0, 0), 1), (colour, 0)):
        origin = (at[0] + offset, at[1] + offset)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, tint, 1, cv2.LINE_AA)


def render(snapshot: Snapshot, config: Config, screen: tuple[int, int]) -> np.ndarray:
    """Draw the debug image for one snapshot."""
    source_height, source_width = snapshot.image.shape[:2]
    width = config.ui.width
    height = round(source_height * width / source_width)
    image = cv2.resize(snapshot.image, (width, height), interpolation=cv2.INTER_LINEAR)

    def px(point: Point) -> tuple[int, int]:
        return round(point[0] * width), round(point[1] * height)

    calibrating = snapshot.state is State.CALIBRATING
    if calibrating:  # The default region is shown as a hint for where the corners should be
        hint = np.array([px(c) for c in box_corners(config.mapping.default_box)])
        cv2.polylines(image, [hint], True, _GREY, 1, cv2.LINE_AA)
        for corner in snapshot.corners:
            cv2.circle(image, px(corner), 7, _GREEN, -1, cv2.LINE_AA)
    else:
        region = np.array([px(c) for c in snapshot.corners])
        cv2.polylines(image, [region], True, _CYAN, 2, cv2.LINE_AA)

    if snapshot.hand is not None:
        points = [px(p) for p in snapshot.hand.landmarks]
        for a, b in _BONES:
            cv2.line(image, points[a], points[b], _WHITE, 1, cv2.LINE_AA)
        for point in points:
            cv2.circle(image, point, 3, _GREEN, -1, cv2.LINE_AA)
        tip = points[INDEX_TIP]
        cv2.circle(image, tip, 8, _RED, 2, cv2.LINE_AA)
        # Ring fills up while a calibration corner or an open palm is held
        progress = snapshot.progress if calibrating else snapshot.palm_progress
        cv2.ellipse(image, tip, (18, 18), -90, 0, 360 * progress, _CYAN, 4, cv2.LINE_AA)

    _draw_status(image, snapshot, config)
    if snapshot.pose is not None and not calibrating:
        _draw_gesture(image, snapshot, snapshot.pose, config)
    if calibrating:
        _text(image, snapshot.message, (12, height - 66), _RED)
        _text(image, snapshot.prompt, (12, height - 40), _CYAN, 0.65)
    keys = config.hotkeys
    help_line = f"{keys.pause}: pause/resume   {keys.calibrate}: calibrate   {keys.mode}: mode   {keys.kill}: QUIT"
    _text(image, help_line, (12, height - 12), _WHITE, 0.45)
    _draw_screen_preview(image, snapshot, screen)
    return image


def _draw_status(image: np.ndarray, snapshot: Snapshot, config: Config) -> None:
    """Top-left: state, rates and latency; red when a performance target is missed."""
    rate_ok = snapshot.tracking_fps >= config.perf.target_fps
    latency_ok = snapshot.latency_ms <= config.perf.target_latency_ms
    rate = f"tracking {snapshot.tracking_fps:.0f} fps (camera {snapshot.camera_fps:.0f})"
    latency = f"latency {snapshot.latency_ms:.0f} ms (detect {snapshot.detect_ms:.0f})"
    _text(image, f"{snapshot.state.value} ({snapshot.mode})", (12, 28), _STATE_COLOURS[snapshot.state], 0.8)
    _text(image, rate, (12, 52), _GREEN if rate_ok else _RED)
    _text(image, latency, (12, 72), _GREEN if latency_ok else _RED)
    _text(image, "hand OK" if snapshot.hand else "no hand", (12, 92), _GREEN if snapshot.hand else _GREY)
    if not snapshot.calibrated and snapshot.state is not State.CALIBRATING:
        _text(image, "not calibrated (default region)", (12, 112), _AMBER)


def _draw_gesture(image: np.ndarray, snapshot: Snapshot, pose: HandPose, config: Config) -> None:
    """Right side: gesture phase, pinch distances against their thresholds, finger states."""
    settings = config.gestures
    width = image.shape[1] // 5
    x, y = image.shape[1] - width - 12, image.shape[0] // 2
    frozen = snapshot.phase not in (Phase.POINT, Phase.DRAG)
    label = snapshot.phase.value + (" (cursor frozen)" if frozen else "")
    _text(image, label, (x, y), _AMBER if frozen else _GREEN)
    _text(image, snapshot.last_action.upper(), (x, y - 24), _CYAN, 0.65)
    for row, (name, value) in enumerate((("index", pose.index_pinch), ("middle", pose.middle_pinch))):
        top = y + 14 + row * 34
        _text(image, f"{name} pinch {value:.2f}", (x, top + 12), _WHITE, 0.42)
        colour = _GREEN if value < settings.pinch_close else _GREY
        cv2.rectangle(image, (x, top + 18), (x + round(width * min(value, 1.0)), top + 25), colour, -1)
        for threshold in (settings.pinch_close, settings.pinch_open):
            mark = x + round(width * threshold)
            cv2.line(image, (mark, top + 15), (mark, top + 28), _RED, 2)
    for i, (name, value) in enumerate(zip("IMRP", pose.extension, strict=True)):
        straight, curled = value > settings.finger_extended_above, value < settings.finger_curled_below
        colour = _GREEN if straight else _RED if curled else _AMBER
        _text(image, f"{name} {value:.2f}", (x + i * width // 4, y + 100), colour, 0.38)


def _draw_screen_preview(image: np.ndarray, snapshot: Snapshot, screen: tuple[int, int]) -> None:
    """Top-right: miniature of the screen. Red = raw position, green = cursor."""
    w = image.shape[1] // 5
    h = round(w * screen[1] / screen[0])
    x0, y0 = image.shape[1] - w - 12, 12
    image[y0 : y0 + h, x0 : x0 + w] //= 3
    cv2.rectangle(image, (x0, y0), (x0 + w, y0 + h), _GREY, 1)
    for point, colour in ((snapshot.raw, _RED), (snapshot.cursor, _GREEN)):
        if point is not None:
            at = (round(x0 + point[0] * w), round(y0 + point[1] * h))
            cv2.circle(image, at, 4, colour, -1, cv2.LINE_AA)


class DebugView:
    """The window itself. OpenCV requires all calls to come from the main thread."""

    def __init__(self, config: Config, screen: tuple[int, int]) -> None:
        self._config = config
        self._screen = screen
        cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
        if config.ui.topmost:
            cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_TOPMOST, 1)

    def show(self, snapshot: Snapshot | None) -> bool:
        """Draw a snapshot if given and process window events. False = window was closed."""
        if snapshot is not None:
            cv2.imshow(_WINDOW, render(snapshot, self._config, self._screen))
        cv2.waitKey(1)
        return cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1

    def close(self) -> None:
        """Close the window."""
        cv2.destroyAllWindows()
