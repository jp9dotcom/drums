"""Wrapper around the MediaPipe Tasks PoseLandmarker (whole body)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from config import resolve

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)

Point = tuple[float, float]

# MediaPipe landmark numbers as (one side, other side)
NOSE = 0
SHOULDERS, ELBOWS, WRISTS, KNUCKLES = (11, 12), (13, 14), (15, 16), (19, 20)
HIPS, KNEES, ANKLES, TOES = (23, 24), (25, 26), (27, 28), (31, 32)


@dataclass(frozen=True)
class Body:
    """33 landmarks in image heights (x and y have equal scale) with visibility 0-1."""

    points: tuple[Point, ...]
    visibility: tuple[float, ...]

    def visible(self, *indices: int, minimum: float) -> bool:
        """True if every given landmark is inside the picture and not hidden."""
        return all(
            self.visibility[i] >= minimum and -0.02 <= self.points[i][1] <= 1.02 for i in indices
        )


class BodyTracker:
    """Detects one person per frame, on the CPU. Use from a single thread."""

    def __init__(self, model_path: str) -> None:
        path = resolve(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Body model missing: {path}. Download it once from {MODEL_URL}")
        self._landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
            )
        )
        self._last_ms = -1

    def detect(self, image_bgr: np.ndarray, t: float) -> Body | None:
        """Find the person in a frame captured at ``t`` seconds."""
        # MediaPipe requires strictly increasing timestamps.
        self._last_ms = max(self._last_ms + 1, int(t * 1000))
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._last_ms)
        if not result.pose_landmarks:
            return None
        aspect = image_bgr.shape[1] / image_bgr.shape[0]
        landmarks = result.pose_landmarks[0]
        return Body(
            points=tuple((p.x * aspect, p.y) for p in landmarks),
            visibility=tuple(float(p.visibility or 0.0) for p in landmarks),
        )

    def close(self) -> None:
        """Release the model."""
        self._landmarker.close()
