"""Low-latency playback of overlapping sounds."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)


class Mixer:
    """Adds all playing sounds together. ``mix`` runs on the audio thread."""

    def __init__(self, volume: float) -> None:
        self._volume = volume
        self._incoming: deque[tuple[np.ndarray, float]] = deque()  # Thread-safe append/popleft
        self._playing: list[tuple[np.ndarray, float, int]] = []  # Sound, gain, position

    def play(self, sound: np.ndarray, gain: float) -> None:
        """Start a sound, shape (samples, 1) or (samples, 2), at the next audio block."""
        self._incoming.append((sound, gain))

    def mix(self, frames: int) -> np.ndarray:
        """Return the next block, shape (frames, 2), softly limited to [-1, 1]."""
        while self._incoming:
            sound, gain = self._incoming.popleft()
            self._playing.append((sound, gain, 0))
        block = np.zeros((frames, 2), np.float32)
        still_playing = []
        for sound, gain, position in self._playing:
            part = sound[position : position + frames]
            block[: len(part)] += gain * part
            if position + frames < len(sound):
                still_playing.append((sound, gain, position + frames))
        self._playing = still_playing
        return np.tanh(self._volume * block)


def _output_device() -> tuple[int, int]:
    """Best output device and its sample rate. WASAPI has far less delay than the default."""
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
            device = api["default_output_device"]
            return device, int(sd.query_devices(device)["default_samplerate"])
    info = sd.query_devices(kind="output")
    log.warning("WASAPI audio not available; drum sounds will be noticeably delayed")
    return info["index"], int(info["default_samplerate"])


class AudioOutput:
    """Plays a mixer through the speakers."""

    def __init__(self, mixer: Mixer) -> None:
        device, self.rate = _output_device()
        self._mixer = mixer
        self._stream = sd.OutputStream(
            device=device,
            samplerate=self.rate,
            channels=2,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        name = sd.query_devices(device)["name"]
        log.info("Audio: %s, %d Hz, %.0f ms delay", name, self.rate, self._stream.latency * 1000)

    def _callback(self, out: np.ndarray, frames: int, _time: Any, _status: Any) -> None:
        out[:] = self._mixer.mix(frames)

    def close(self) -> None:
        """Stop playback."""
        self._stream.close()
