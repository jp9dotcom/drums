"""Tracking pipeline: newest frame -> hand -> gestures -> pointer -> mouse."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from capture.camera import CameraThread, Frame
from config import Config, resolve
from input.calibration import CornerCalibrator
from input.gestures import (
    INDEX_KNUCKLE,
    Action,
    Event,
    GestureMachine,
    HandPose,
    Phase,
    measure_pose,
)
from input.mapping import (
    AbsoluteMapper,
    Point,
    box_corners,
    load_calibration,
    save_calibration,
    to_pixels,
)
from input.mouse import SafeMouse
from input.pointer import ABSOLUTE, RELATIVE, Pointer
from latest import Latest
from perf import PerfStats
from tracking.hands import Hand, HandTracker

log = logging.getLogger(__name__)


class State(Enum):
    """What the pipeline does with a detected hand."""

    PAUSED = "PAUSED"
    ACTIVE = "ACTIVE"
    CALIBRATING = "CALIBRATING"


@dataclass(frozen=True)
class Snapshot:
    """Everything the debug view needs for one processed frame."""

    image: np.ndarray
    state: State
    hand: Hand | None
    raw: Point | None
    cursor: Point | None
    corners: list[Point]
    calibrated: bool
    prompt: str
    message: str
    progress: float
    mode: str
    phase: Phase
    pose: HandPose | None
    palm_progress: float
    last_action: str
    camera_fps: float
    tracking_fps: float
    latency_ms: float
    detect_ms: float


class Pipeline(threading.Thread):
    """Runs tracking on its own thread. Control methods may be called from any thread."""

    def __init__(
        self,
        config: Config,
        camera: CameraThread,
        mouse: SafeMouse,
        screen: tuple[int, int],
    ) -> None:
        super().__init__(name="tracking", daemon=True)
        self._config = config
        self._camera = camera
        self._mouse = mouse
        self._screen = screen
        self._lock = threading.Lock()  # Guards state, calibrator, pointer and gestures
        self._stop_event = threading.Event()
        self._state = State.PAUSED
        self._calibrator: CornerCalibrator | None = None
        self._perf = PerfStats(config.perf.window)
        self._last_hand_at = float("-inf")
        self._calibration_path = resolve(config.mapping.calibration_file)
        saved = load_calibration(
            self._calibration_path, config.camera.mirror, config.calibration.min_area
        )
        self._calibrated = saved is not None
        mapper = AbsoluteMapper(saved or box_corners(config.mapping.default_box))
        self._pointer = Pointer(mapper, config.mapping, config.filter)
        self._gestures = GestureMachine(config.gestures)
        self._grip: Point | None = None  # Knuckle-to-fingertip vector while dragging
        self._last_pixel: tuple[int, int] | None = None
        self._last_click: tuple[float, Point] | None = None
        self._last_action = ("", float("-inf"))
        self._gesture_trace = (Phase.POINT, 0.0, 9.9, 9.9)  # Phase, start, closest distances
        self.snapshots: Latest[Snapshot] = Latest()

    @property
    def state(self) -> State:
        """Current state."""
        return self._state

    def toggle_pause(self) -> None:
        """Switch between PAUSED and ACTIVE. During calibration: cancel it and pause."""
        with self._lock:
            self._toggle_pause()

    def toggle_mode(self) -> None:
        """Switch between absolute and relative (trackpad-like) movement."""
        with self._lock:
            self._pointer.mode = RELATIVE if self._pointer.mode == ABSOLUTE else ABSOLUTE
            log.info("Mode: %s", self._pointer.mode)
            self._restart_control()

    def start_calibration(self) -> None:
        """Start, or restart, recording the interaction region."""
        with self._lock:
            self._calibrator = CornerCalibrator(self._config.calibration, time.perf_counter())
            self._set_state(State.CALIBRATING)
            log.info("Calibration %s", self._calibrator.prompt)

    def stop(self) -> None:
        """Ask the thread to finish."""
        self._stop_event.set()

    def run(self) -> None:
        """Track until stopped. Any failure disables the mouse for good."""
        try:
            tracker = HandTracker(self._config.tracking)
            try:
                self._loop(tracker)
            finally:
                tracker.close()
        except Exception:
            log.exception("Tracking failed; mouse control is disabled")
        finally:
            self._mouse.kill()

    def _toggle_pause(self) -> None:
        self._calibrator = None
        self._set_state(State.ACTIVE if self._state is State.PAUSED else State.PAUSED)

    def _set_state(self, state: State) -> None:
        self._state = state
        self._mouse.set_enabled(state is State.ACTIVE)  # Also releases a held button
        self._restart_control()
        log.info("State: %s", state.value)

    def _restart_control(self) -> None:
        """Drop any gesture in progress and start pointing from the real cursor position."""
        self._mouse.release()
        self._gestures.reset()
        self._pointer.restart()
        self._grip = None
        self._last_pixel = None
        if self._pointer.mode == RELATIVE:
            x, y = self._mouse.position()
            width, height = self._screen
            self._pointer.position = (
                min(1.0, max(0.0, x / (width - 1))),
                min(1.0, max(0.0, y / (height - 1))),
            )

    def _loop(self, tracker: HandTracker) -> None:
        seen, next_log = 0, time.perf_counter() + self._config.perf.log_interval_s
        while not self._stop_event.is_set():
            seen, frame = self._camera.frames.get_newer(seen, timeout=0.5)
            if frame is None:
                with self._lock:  # Camera stalled: treat as no hand, so a drag is released
                    self._handle(self._gestures.update(None, time.perf_counter()), 0.0)
                continue
            started = time.perf_counter()
            hand = tracker.detect(frame.image, frame.captured_at)
            detected = time.perf_counter()
            with self._lock:
                self.process(frame, hand)
            finished = time.perf_counter()

            self._perf.add("wait", (started - frame.captured_at) * 1000)
            self._perf.add("detect", (detected - started) * 1000)
            self._perf.add("gesture+move", (finished - detected) * 1000)
            self._perf.add("total", (finished - frame.captured_at) * 1000)
            self._perf.tick(finished)
            if finished >= next_log:
                log.info("camera %.1f fps, tracking %s", self._camera.fps, self._perf.summary())
                next_log = finished + self._config.perf.log_interval_s

    def process(self, frame: Frame, hand: Hand | None) -> None:
        """Handle the tracking result of one frame."""
        t = frame.captured_at
        pose: HandPose | None = None
        if hand is not None:
            height, width = frame.image.shape[:2]
            pose = measure_pose(hand, width / height, self._config.gestures.palm_width_scale)

        if self._calibrator is not None:
            self._calibrate(self._calibrator, hand, t)
        else:
            self._control(hand, pose, t)
        self._publish(frame, hand, pose)

    def _control(self, hand: Hand | None, pose: HandPose | None, t: float) -> None:
        """Update gestures and cursor. Runs while paused too; SafeMouse blocks the output."""
        events = self._gestures.update(pose, t)
        self._trace_gesture(pose, t)
        if Event(Action.TOGGLE_PAUSE) in events:
            log.info("Open palm held")
            self._toggle_pause()
            return
        if hand is not None:
            self._move_pointer(hand, t)
        self._handle(events, t)

    def _trace_gesture(self, pose: HandPose | None, t: float) -> None:
        """Log each finished gesture phase with its closest pinch distances, for tuning."""
        phase, since, index, middle = self._gesture_trace
        if pose is not None:
            index, middle = min(index, pose.index_pinch), min(middle, pose.middle_pinch)
        now = self._gestures.phase
        if now is not phase:
            log.info(
                "gesture %s -> %s after %.2f s, closest index %.2f middle %.2f",
                phase.value, now.value, t - since, index, middle,
            )  # fmt: skip
            here = (pose.index_pinch, pose.middle_pinch) if pose else (9.9, 9.9)
            index, middle, since = *here, t
        self._gesture_trace = (now, since, index, middle)

    def _move_pointer(self, hand: Hand, t: float) -> None:
        pointer, gestures = self._pointer, self._gestures
        if t - self._last_hand_at > self._config.tracking.hand_lost_reset_s:
            pointer.restart()
        self._last_hand_at = t

        if gestures.cursor_frozen:
            self._grip = None
            if not pointer.frozen:
                if gestures.phase is Phase.SETTLE:  # End of a drag: stay exactly here
                    pointer.freeze(t)
                else:
                    pointer.freeze(gestures.frozen_since)
        else:
            if pointer.frozen:
                pointer.unfreeze()
            pointer.follow(self._drag_point(hand), t)

        pixel = to_pixels(pointer.position, self._screen)
        if pixel != self._last_pixel:  # A resting hand leaves the real mouse usable
            self._mouse.move_to(*pixel)
            self._last_pixel = pixel

    def _drag_point(self, hand: Hand) -> Point:
        """The point that steers the cursor: the fingertip, or the knuckle while dragging.

        Opening the fingers moves the tip but hardly the knuckle, so drops stay accurate. The
        distance between them at the start of the drag is kept, so the mapping still applies.
        """
        tip = hand.index_tip
        if self._gestures.phase is not Phase.DRAG:
            return tip
        knuckle = hand.landmarks[INDEX_KNUCKLE]
        if self._grip is None:
            self._grip = (tip[0] - knuckle[0], tip[1] - knuckle[1])
        return knuckle[0] + self._grip[0], knuckle[1] + self._grip[1]

    def _handle(self, events: list[Event], t: float) -> None:
        """Send gesture events to the mouse, at the current cursor position."""
        for event in events:
            if event.action is Action.CLICK:
                self._snap_double_click(t)
            if event.action is not Action.DRAG_END:
                self._mouse.move_to(*to_pixels(self._pointer.position, self._screen))
            match event.action:
                case Action.CLICK:
                    sent = self._mouse.click()
                case Action.RIGHT_CLICK:
                    sent = self._mouse.click(right=True)
                case Action.DRAG_START:
                    sent = self._mouse.press()
                case Action.DRAG_END:
                    sent = self._mouse.release()
                case Action.SCROLL:
                    sent = self._mouse.scroll(event.amount)
                case _:
                    continue
            self._last_action = (event.action.value, t)
            if event.action is not Action.SCROLL:
                x, y = to_pixels(self._pointer.position, self._screen)
                log.info("%s at %d,%d%s", event.action.value, x, y, "" if sent else " (paused)")

    def _snap_double_click(self, t: float) -> None:
        """Put a quick second click exactly on the first, as Windows requires for double clicks."""
        config, position = self._config.gestures, self._pointer.position
        if self._last_click is not None:
            then, where = self._last_click
            near = math.dist(position, where) < config.double_click_radius
            if t - then < config.double_click_s and near:
                self._pointer.position = where
        self._last_click = (t, self._pointer.position)

    def _publish(self, frame: Frame, hand: Hand | None, pose: HandPose | None) -> None:
        calibrator = self._calibrator
        action, when = self._last_action
        recent = frame.captured_at - when < self._config.ui.action_display_s
        self.snapshots.put(
            Snapshot(
                image=frame.image,
                state=self._state,
                hand=hand,
                raw=self._pointer.mapper(hand.index_tip) if hand else None,
                cursor=self._pointer.position if hand else None,
                corners=list(calibrator.corners) if calibrator else self._pointer.mapper.corners,
                calibrated=self._calibrated,
                prompt=calibrator.prompt if calibrator else "",
                message=calibrator.message if calibrator else "",
                progress=calibrator.progress if calibrator else 0.0,
                mode=self._pointer.mode,
                phase=self._gestures.phase,
                pose=pose,
                palm_progress=self._gestures.palm_progress,
                last_action=action if recent else "",
                camera_fps=self._camera.fps,
                tracking_fps=self._perf.fps,
                latency_ms=self._perf.percentile("total", 50),
                detect_ms=self._perf.percentile("detect", 50),
            )
        )

    def _calibrate(self, calibrator: CornerCalibrator, hand: Hand | None, t: float) -> None:
        if not calibrator.update(hand.index_tip if hand else None, t):
            return
        log.info("Calibration %s", calibrator.message or calibrator.prompt)
        if not calibrator.done:
            return
        self._pointer.mapper = AbsoluteMapper(calibrator.corners)
        self._calibrated = True
        self._calibrator = None
        try:
            save_calibration(
                self._calibration_path, calibrator.corners, self._config.camera.mirror
            )
            log.info("Calibration saved to %s", self._calibration_path)
        except OSError:
            log.exception("Calibration works for this session but could not be saved")
        self._set_state(State.PAUSED)
