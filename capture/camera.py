"""Threaded webcam capture that always offers the newest frame."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras

from config import CameraConfig
from latest import Latest
from perf import PerfStats

log = logging.getLogger(__name__)

_BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}


@dataclass(frozen=True)
class Frame:
    """One BGR image and the time (``perf_counter`` seconds) it arrived from the driver."""

    image: np.ndarray
    captured_at: float


def open_camera(config: CameraConfig) -> cv2.VideoCapture | None:
    """Open and configure the camera, or return ``None`` if it is unavailable."""
    if config.backend not in _BACKENDS:
        raise ValueError(f"camera.backend must be one of {sorted(_BACKENDS)}")
    capture = cv2.VideoCapture(config.index, _BACKENDS[config.backend])
    if not capture.isOpened():
        capture.release()
        return None
    if config.fourcc:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.fourcc))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
    capture.set(cv2.CAP_PROP_FPS, config.fps)
    return capture


class CameraThread(threading.Thread):
    """Reads continuously so the driver never queues old frames; reopens a lost camera."""

    def __init__(self, config: CameraConfig, perf_window: int) -> None:
        super().__init__(name="camera", daemon=True)
        self._config = config
        self._stop_event = threading.Event()
        self._perf = PerfStats(perf_window)
        self.frames: Latest[Frame] = Latest()

    @property
    def fps(self) -> float:
        """Measured camera frame rate."""
        return self._perf.fps

    def stop(self) -> None:
        """Ask the thread to release the camera and finish."""
        self._stop_event.set()

    def run(self) -> None:
        """Keep the camera open and publish frames until stopped."""
        while not self._stop_event.is_set():
            capture = open_camera(self._config)
            if capture is None:
                log.error(
                    "Cannot open camera %d. Is another app using it, or is camera access "
                    "blocked in Windows privacy settings? Retrying.",
                    self._config.index,
                )
            else:
                try:
                    self._read_until_failure(capture)
                finally:
                    capture.release()
            self._stop_event.wait(self._config.reopen_delay_s)

    def _read_until_failure(self, capture: cv2.VideoCapture) -> None:
        failures, first = 0, True
        while not self._stop_event.is_set():
            ok, image = capture.read()
            now = time.perf_counter()
            if not ok:
                failures += 1
                if failures >= self._config.max_read_failures:
                    log.error("Camera stopped delivering frames; reopening it")
                    return
                time.sleep(0.01)
                continue
            failures = 0
            if first:
                log.info("Camera delivering %dx%d", image.shape[1], image.shape[0])
                first = False
            if self._config.mirror:
                image = cv2.flip(image, 1)
            self._perf.tick(now)
            self.frames.put(Frame(image, now))


def camera_report(config: CameraConfig, seconds: float = 3.0) -> str:
    """List cameras and measure the configured one's real resolution and frame rate."""
    lines = ["Cameras:"]
    for info in enumerate_cameras(_BACKENDS[config.backend]):
        lines.append(f"  index {info.index}: {info.name}")
    capture = open_camera(config)
    if capture is None:
        return "\n".join([*lines, f"Camera {config.index} could not be opened."])
    try:
        ok, image = capture.read()
        frames, start = 0, time.perf_counter()
        while ok and time.perf_counter() - start < seconds:
            ok, latest = capture.read()
            if ok:
                image = latest
                frames += 1
        elapsed = time.perf_counter() - start
    finally:
        capture.release()
    if frames == 0:
        return "\n".join([*lines, f"Camera {config.index} opened but delivered no frames."])
    lines.append(
        f"Camera {config.index}: {image.shape[1]}x{image.shape[0]}, "
        f"{frames / elapsed:.1f} fps measured, mean brightness {image.mean():.0f}/255"
    )
    return "\n".join(lines)
