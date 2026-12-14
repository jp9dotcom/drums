"""Maps the fingertip from the interaction region to the screen."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

Point = tuple[float, float]

#: Corner order used everywhere, matching UNIT_SQUARE.
CORNER_NAMES = ("TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT")
UNIT_SQUARE: tuple[Point, ...] = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def box_corners(box: Sequence[float]) -> list[Point]:
    """Convert ``[left, top, right, bottom]`` to four corners."""
    left, top, right, bottom = box
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def check_corners(corners: Sequence[Point], min_area: float) -> str | None:
    """Return why ``corners`` is unusable as a region, or ``None`` if it is fine."""
    pts = np.asarray(corners, dtype=float)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return "four corners are required"
    edges = np.roll(pts, -1, axis=0) - pts
    following = np.roll(edges, -1, axis=0)
    # In image coordinates (y down), TL->TR->BR->BL turns the same way (positive) at every corner.
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if (turns <= 1e-6).any():
        return "corners are in the wrong order or do not form a four-sided region"
    x, y = pts.T
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < min_area:
        return f"region is too small ({area:.3f} of the image, minimum {min_area})"
    return None


class AbsoluteMapper:
    """Maps a four-sided image region onto the unit square with a perspective transform.

    People do not draw perfect rectangles in the air, so the real quadrilateral is
    used instead of its bounding box. Points outside are moved to the nearest edge.
    """

    def __init__(self, corners: Sequence[Point]) -> None:
        problem = check_corners(corners, min_area=0.0)
        if problem:
            raise ValueError(problem)
        self.corners: list[Point] = [(float(x), float(y)) for x, y in corners]
        self._matrix = cv2.getPerspectiveTransform(
            np.array(self.corners, dtype=np.float32), np.array(UNIT_SQUARE, dtype=np.float32)
        )

    def __call__(self, point: Point) -> Point:
        """Map a normalised image point to a normalised screen point in [0, 1]."""
        x, y = self._clamp_to_region(point)
        u, v, w = self._matrix @ np.array([x, y, 1.0])
        return float(np.clip(u / w, 0.0, 1.0)), float(np.clip(v / w, 0.0, 1.0))

    def _clamp_to_region(self, point: Point) -> Point:
        """Return ``point`` if inside the region, else the nearest point on its edge."""
        p = np.asarray(point, dtype=float)
        best, best_distance, inside = p, np.inf, True
        for i in range(4):
            a, b = np.array(self.corners[i]), np.array(self.corners[(i + 1) % 4])
            edge, offset = b - a, p - a
            if edge[0] * offset[1] - edge[1] * offset[0] < 0:
                inside = False
            nearest = a + np.clip(offset @ edge / (edge @ edge), 0.0, 1.0) * edge
            distance = float(np.linalg.norm(p - nearest))
            if distance < best_distance:
                best, best_distance = nearest, distance
        return point if inside else (float(best[0]), float(best[1]))


def to_pixels(point: Point, size: tuple[int, int]) -> tuple[int, int]:
    """Convert a normalised screen point to a pixel on a ``(width, height)`` screen."""
    return round(point[0] * (size[0] - 1)), round(point[1] * (size[1] - 1))


def save_calibration(path: Path, corners: Sequence[Point], mirrored: bool) -> None:
    """Write calibrated corners to JSON, replacing any previous file in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "corners": [list(c) for c in corners],
        "corner_order": list(CORNER_NAMES),
        "mirrored": mirrored,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_calibration(path: Path, mirrored: bool, min_area: float) -> list[Point] | None:
    """Read calibrated corners, or ``None`` if there is no usable calibration."""
    if not path.exists():
        return None
    corners: list[Point] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        corners = [(float(x), float(y)) for x, y in data["corners"]]
        problem = check_corners(corners, min_area)
        if data["mirrored"] != mirrored:
            problem = "it was made with a different camera.mirror setting"
    except (OSError, ValueError, KeyError, TypeError) as error:
        problem = f"unreadable ({error!r})"
    if problem:
        log.warning("Ignoring calibration file %s: %s", path, problem)
        return None
    return corners
