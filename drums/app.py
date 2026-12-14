"""Air drum programs: finger pads, or a full kit played with the whole body.

Neither has any access to the mouse.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

import cv2
import numpy as np

from capture.camera import CameraThread, Frame
from config import Config, resolve
from drums.body_kit import BodyDrummer
from drums.body_view import draw_body_kit
from drums.kit import Pad, StrikeDetector, load_pads
from drums.mixer import AudioOutput, Mixer
from drums.samples import samples_available
from drums.soundkits import KIT_NAMES, SYNTH, build_kit
from input.hotkeys import HotkeyListener
from perf import PerfStats
from tracking.body import Body, BodyTracker
from tracking.hands import Hand, HandTracker

log = logging.getLogger(__name__)

_WINDOW = "AirTouch drums"
_WHITE, _GREEN = (245, 245, 245), (90, 220, 90)  # BGR
_COLOURS = {
    "crash": (60, 200, 250),
    "hihat": (90, 230, 230),
    "snare": (90, 90, 240),
    "kick": (230, 140, 60),
    "tom": (210, 100, 200),
    "floor_tom": (120, 200, 90),
}


class Instrument(Protocol):
    """A way to play the drums with the camera."""

    width: int  # Window width in pixels

    def play(self, frame: Frame) -> list[tuple[str, float]]:
        """Process one frame and return (sound, strength 0-1) for each hit."""

    def draw(self, image: np.ndarray, glow: dict[str, float]) -> np.ndarray:
        """Draw the latest frame, already resized. ``glow`` maps sounds to 1 (just hit) .. 0."""

    def close(self) -> None:
        """Release the tracking model."""


def draw_pads(
    image: np.ndarray, pads: list[Pad], glow: dict[str, float], hands: list[Hand]
) -> np.ndarray:
    """Draw the finger pads."""
    height, width = image.shape[:2]
    overlay = image.copy()
    boxes = []
    for pad in pads:
        x0, x1, y = round(pad.left * width), round(pad.right * width), round(pad.surface * height)
        light = glow.get(pad.sound, 0.0)
        colour = _COLOURS.get(pad.sound, _WHITE)
        boxes.append((pad, x0, x1, y, light, colour))
        cv2.rectangle(overlay, (x0, y), (x1, y + round(height * (0.05 + 0.04 * light))), colour, -1)
    image = cv2.addWeighted(overlay, 0.55, image, 0.45, 0)
    for pad, x0, x1, y, light, colour in boxes:
        bright = light > 0.5
        cv2.line(image, (x0, y), (x1, y), _WHITE if bright else colour, 6 if bright else 3)
        label = pad.sound.replace("_", " ").upper()
        cv2.putText(image, label, (x0 + 4, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA)
    for hand in hands:
        x, y = hand.index_tip
        cv2.circle(image, (round(x * width), round(y * height)), 10, _GREEN, -1, cv2.LINE_AA)
    return image


class FingerDrums:
    """Pads struck with the index fingers, close to the laptop."""

    def __init__(self, config: Config) -> None:
        self.width = config.ui.width
        self._pads = load_pads(config.drums.pads)
        self._detector = StrikeDetector(self._pads, config.drums)
        self._tracker = HandTracker(config.tracking, num_hands=2)
        self._hands: list[Hand] = []

    def play(self, frame: Frame) -> list[tuple[str, float]]:
        """Track hands and return the hits."""
        self._hands = self._tracker.detect_all(frame.image, frame.captured_at)
        hits = self._detector.update([h.index_tip for h in self._hands], frame.captured_at)
        return [(hit.pad.sound, hit.strength) for hit in hits]

    def draw(self, image: np.ndarray, glow: dict[str, float]) -> np.ndarray:
        """Draw pads and fingertips."""
        return draw_pads(image, self._pads, glow, self._hands)

    def close(self) -> None:
        """Release the model."""
        self._tracker.close()


class BodyDrums:
    """A full kit placed around a player who sits back from the laptop."""

    def __init__(self, config: Config) -> None:
        self.width = config.body_drums.window_width
        self._drummer = BodyDrummer(config.body_drums, config.camera.mirror)
        self._tracker = BodyTracker(config.body_drums.model_path)
        self._body: Body | None = None
        self._had_kit = False

    def play(self, frame: Frame) -> list[tuple[str, float]]:
        """Track the body and return the hits."""
        self._body = self._tracker.detect(frame.image, frame.captured_at)
        hits = self._drummer.update(self._body, frame.captured_at)
        placement = self._drummer.fitter.placement
        if (placement is not None) != self._had_kit:
            self._had_kit = placement is not None
            feet = "visible" if self._drummer.feet_visible else "NOT visible"
            log.info("Kit %s, kick foot %s", f"placed: {placement}" if placement else "removed", feet)
        return [(hit.sound, hit.strength) for hit in hits]

    def draw(self, image: np.ndarray, glow: dict[str, float]) -> np.ndarray:
        """Draw the kit and the player's sticks."""
        return draw_body_kit(image, self._body, self._drummer, glow)

    def close(self) -> None:
        """Release the model."""
        self._tracker.close()


def run_drums(config: Config, instrument: Instrument) -> int:
    """Play until Esc, the kill hotkey or the window is closed. Returns the exit code."""
    mixer = Mixer(config.drums.volume)
    audio = AudioOutput(mixer)
    folder = resolve(config.drums.samples_folder)
    names = KIT_NAMES
    if not samples_available(folder):
        log.warning("Rock kits need a one-time download: python main.py --download-sounds")
        names = (SYNTH,)
    log.info("Preparing sounds...")
    kits = [build_kit(name, folder, audio.rate) for name in names]
    kit = kits[names.index(config.drums.sound_kit) if config.drums.sound_kit in names else 0]
    choices = "  ".join(f"{i}: {k.title.lower()}" for i, k in enumerate(kits, start=1))

    quit_event = threading.Event()
    hotkeys = HotkeyListener({config.hotkeys.kill: quit_event.set})
    if hotkeys.start():
        log.warning("%s is in use (is AirTouch already running?); quit with Esc", config.hotkeys.kill)
    camera = CameraThread(config.camera, config.perf.window)
    camera.start()
    cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
    log.info("Drums ready with %s. Keys in the window: %s, Esc = quit", kit.title, choices)

    perf = PerfStats(config.perf.window)
    last_hit: dict[str, float] = {}
    seen, next_log = 0, time.perf_counter() + config.perf.log_interval_s
    try:
        while not quit_event.is_set():
            seen, frame = camera.frames.get_newer(seen, timeout=0.05)
            if frame is not None:
                for sound, strength in instrument.play(frame):
                    mixer.play(kit.pick(sound, strength), strength)  # Before any drawing
                    last_hit[sound] = time.perf_counter()
                    log.info("hit %s, strength %.2f", sound, strength)
                now = time.perf_counter()
                perf.add("sound", (now - frame.captured_at) * 1000)

                glow = {s: max(0.0, 1 - (now - t) / config.drums.glow_s) for s, t in last_hit.items()}
                height = round(frame.image.shape[0] * instrument.width / frame.image.shape[1])
                image = instrument.draw(cv2.resize(frame.image, (instrument.width, height)), glow)
                cv2.putText(image, f"{kit.title}   {choices}  Esc: quit   {perf.fps:.0f} fps", (10, height - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA)  # fmt: skip
                cv2.imshow(_WINDOW, image)
                done = time.perf_counter()
                perf.add("draw", (done - now) * 1000)
                perf.tick(done)
                if done >= next_log:
                    log.info("drums %s", perf.summary())
                    next_log = done + config.perf.log_interval_s
            key = cv2.waitKey(1)
            if ord("1") <= key < ord("1") + len(kits):
                kit = kits[key - ord("1")]
                mixer.play(kit.pick("snare", 1.0), 0.8)  # Let the player hear the change
                log.info("Sound kit: %s", kit.title)
            if key == 27 or cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        hotkeys.stop()
        audio.close()
        camera.join(timeout=3.0)
        instrument.close()
        cv2.destroyAllWindows()
    return 0
