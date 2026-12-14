"""Wrapper around the MediaPipe Tasks HandLandmarker."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from config import TrackingConfig, resolve

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
INDEX_TIP = 8


@dataclass(frozen=True)
class Hand:
    """21 landmarks; see MediaPipe's hand landmark numbering."""

    landmarks: tuple[tuple[float, float], ...]  # Normalised image coordinates
    world: tuple[tuple[float, float, float], ...]  # Estimated 3D positions in metres

    @property
    def index_tip(self) -> tuple[float, float]:
        """Tip of the index finger."""
        return self.landmarks[INDEX_TIP]


class HandTracker:
    """Detects hands on the CPU. Use from a single thread."""

    def __init__(self, config: TrackingConfig, num_hands: int = 1) -> None:
        path = resolve(config.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Hand model missing: {path}. Download it once from {MODEL_URL}")
        # Passing bytes avoids MediaPipe's problems with non-ASCII Windows paths.
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=num_hands,
                min_hand_detection_confidence=config.min_detection_confidence,
                min_hand_presence_confidence=config.min_presence_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
        )
        self._last_ms = -1

    def detect(self, image_bgr: np.ndarray, t: float) -> Hand | None:
        """Find one hand in a frame captured at ``t`` seconds."""
        hands = self.detect_all(image_bgr, t)
        return hands[0] if hands else None

    def detect_all(self, image_bgr: np.ndarray, t: float) -> list[Hand]:
        """Find up to ``num_hands`` hands, in no particular order."""
        # MediaPipe requires strictly increasing timestamps.
        self._last_ms = max(self._last_ms + 1, int(t * 1000))
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._last_ms)
        return [
            Hand(
                landmarks=tuple((p.x, p.y) for p in image_points),
                world=tuple((p.x, p.y, p.z) for p in world_points),
            )
            for image_points, world_points in zip(
                result.hand_landmarks, result.hand_world_landmarks, strict=True
            )
        ]

    def close(self) -> None:
        """Release the model."""
        self._landmarker.close()
