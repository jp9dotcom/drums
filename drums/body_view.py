"""Draws the full-body drum kit over the mirrored camera picture."""

from __future__ import annotations

import cv2
import numpy as np

from drums.body_kit import BodyDrummer, Drum, Placement
from tracking.body import (
    ANKLES,
    ELBOWS,
    HIPS,
    KNEES,
    KNUCKLES,
    SHOULDERS,
    TOES,
    WRISTS,
    Body,
    Point,
)

Colour = tuple[int, int, int]

_WHITE, _WOOD, _CHROME = (245, 245, 245), (120, 180, 225), (190, 190, 190)  # BGR
_SHELL, _SKIN, _BRASS = (45, 35, 165), (225, 230, 235), (70, 185, 225)
_LIMBS = (
    (SHOULDERS, ELBOWS), (ELBOWS, WRISTS), (WRISTS, KNUCKLES), (SHOULDERS, HIPS),
    (HIPS, KNEES), (KNEES, ANKLES), (ANKLES, TOES),
)  # fmt: skip
_CYMBALS = ("hihat", "crash", "crash2", "ride")
# The bass drum is played with the foot, so this is only where it is drawn.
_KICK = Drum("kick", 0.1, 2.05, 0.62)


def _lighten(colour: Colour, amount: float) -> Colour:
    return tuple(round(c + (255 - c) * amount) for c in colour)  # type: ignore[return-value]


def _draw_drum(image: np.ndarray, drum: Drum, kit: Placement, glow: float) -> None:
    """One drum or cymbal; ``glow`` 0-1 lights it up after a hit."""
    height = image.shape[0]
    cx, cy = kit.to_image(drum.x, drum.y)
    unit = kit.scale * height
    centre = (round(cx * height), round(cy * height))
    radius = max(4, round(drum.size * unit * (1 + 0.08 * glow)))
    if drum.sound == "kick":
        cv2.circle(image, centre, radius, _lighten(_SHELL, glow * 0.6), -1, cv2.LINE_AA)
        cv2.circle(image, centre, round(radius * 0.86), _lighten((60, 60, 60), glow), -1, cv2.LINE_AA)
        cv2.circle(image, centre, radius, _CHROME, 2, cv2.LINE_AA)
    elif drum.sound in _CYMBALS:
        tilt = round(6 * glow) + (8 if drum.x < 0 else -8)
        axes = (radius, max(3, round(radius * 0.24)))
        cv2.line(image, centre, (centre[0], round((cy + 1.2 * kit.scale) * height)), _CHROME, 2, cv2.LINE_AA)
        if drum.sound == "hihat":
            below = (centre[0], centre[1] + round(radius * 0.16))
            cv2.ellipse(image, below, axes, tilt, 0, 360, _lighten(_BRASS, glow * 0.5), -1, cv2.LINE_AA)
        cv2.ellipse(image, centre, axes, tilt, 0, 360, _lighten(_BRASS, glow), -1, cv2.LINE_AA)
        cv2.ellipse(image, centre, axes, tilt, 0, 360, (40, 120, 160), 2, cv2.LINE_AA)
    else:
        depth = round(unit * (0.2 if drum.sound == "snare" else 0.4))
        axes = (radius, max(3, round(radius * 0.36)))
        shell = _CHROME if drum.sound == "snare" else _SHELL
        bottom = (centre[0], centre[1] + depth)
        cv2.ellipse(image, bottom, axes, 0, 0, 180, shell, -1, cv2.LINE_AA)
        cv2.rectangle(image, (centre[0] - radius, centre[1]), (centre[0] + radius, bottom[1]), shell, -1)
        cv2.ellipse(image, centre, axes, 0, 0, 360, _lighten(_SKIN, glow) if glow else _SKIN, -1, cv2.LINE_AA)
        cv2.ellipse(image, centre, axes, 0, 0, 360, (60, 200, 255) if glow > 0.3 else _CHROME, 3, cv2.LINE_AA)


def _banner(image: np.ndarray, text: str, y: float, scale: float) -> None:
    """Large centred text, readable from a few metres away."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(text, font, scale, 2)[0][0]
    if width > image.shape[1] * 0.96:
        scale *= image.shape[1] * 0.96 / width
        width = cv2.getTextSize(text, font, scale, 2)[0][0]
    at = ((image.shape[1] - width) // 2, round(y * image.shape[0]))
    cv2.putText(image, text, (at[0] + 2, at[1] + 2), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(image, text, at, font, scale, _WHITE, 2, cv2.LINE_AA)


def draw_body_kit(
    image: np.ndarray, body: Body | None, drummer: BodyDrummer, glow: dict[str, float]
) -> np.ndarray:
    """Return the picture for one frame. ``glow`` maps sounds to 0-1."""
    height = image.shape[0]

    def px(point: Point) -> tuple[int, int]:
        return round(point[0] * height), round(point[1] * height)

    image = cv2.convertScaleAbs(image, alpha=0.6)  # Dim the room so the kit stands out
    if body is not None:
        for start, end in _LIMBS:
            for a, b in zip(start, end, strict=True):
                if body.visible(a, b, minimum=0.5):
                    cv2.line(image, px(body.points[a]), px(body.points[b]), (200, 160, 90), 3, cv2.LINE_AA)

    placement = drummer.fitter.placement
    if placement is None:
        if body is None:
            _banner(image, "Sit 2-3 m away, facing the camera", 0.12, 1.3)
        elif drummer.fitter.too_close:
            _banner(image, "Too close: move back so the whole kit fits", 0.12, 1.3)
        else:
            percent = round(100 * drummer.fitter.progress)
            _banner(image, f"Sit still, hands down: placing your kit {percent}%", 0.12, 1.3)
    else:
        layer = image.copy()
        # Back to front: the bass drum, then everything from high to low.
        for drum in [_KICK, *sorted(drummer.drums, key=lambda d: d.y)]:
            _draw_drum(layer, drum, placement, glow.get(drum.sound, 0.0))
        image = cv2.addWeighted(layer, 0.8, image, 0.2, 0)
        for stick in drummer.sticks:
            if stick is not None:
                cv2.line(image, px(stick[0]), px(stick[1]), _WOOD, 7, cv2.LINE_AA)
                cv2.circle(image, px(stick[1]), 8, _WHITE, -1, cv2.LINE_AA)
    if body is not None and not drummer.feet_visible:
        _banner(image, "Kick foot not visible: tilt the screen down or move back", 0.95, 1.0)
    return image
