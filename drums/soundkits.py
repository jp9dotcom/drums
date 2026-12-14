"""Sound kits: recordings shaped like a rock producer would, or the synthesised kit.

The two rock kits share the same recordings. What makes records of different eras sound
different is mostly tuning, equalisation, compression and the room, so that is what varies.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from drums import samples, synth

Band = tuple[float, float]  # Centre frequency in Hz, gain in dB

_VARIANTS = (0.0, 0.15, -0.15)  # Semitones; avoids the "machine gun" effect of identical hits


@dataclass(frozen=True)
class Shape:
    """How one recording is processed."""

    recording: str
    level: float = 1.0
    pan: float = 0.0  # -1 left .. 1 right, as seen on the mirrored screen
    pitch: float = 0.0  # Semitones
    eq: tuple[Band, ...] = ()
    squash: float = 0.0  # 0 = natural .. 0.5 = heavily compressed: longer, denser tail
    drive: float = 1.0  # Saturation; higher = more aggressive
    length_s: float = 3.0  # Tail is faded out by then
    room: float = 0.0  # Amount of room sound


@dataclass(frozen=True)
class Room:
    """The space the kit is played in."""

    decay_s: float  # Time to fall by 60 dB
    gate_s: float  # Room sound is cut off here: the big but tight 1980s effect
    bright_hz: float


@dataclass(frozen=True)
class Style:
    """A complete kit."""

    title: str
    room: Room
    shapes: dict[str, Shape]


def _with_toms(tom: Shape) -> dict[str, Shape]:
    return {
        "tom": replace(tom, recording="Tom1", pan=-0.25),
        "tom2": replace(tom, recording="Tom2", pan=0.25),
        "floor_tom": replace(tom, recording="TomFloor", pan=0.5, level=tom.level * 1.05),
    }


STYLES: dict[str, Style] = {
    # Late-1980s stadium rock: deep, loud snare and toms in a big gated room.
    "arena_rock": Style(
        "ARENA ROCK",
        Room(decay_s=1.5, gate_s=0.45, bright_hz=6500),
        {
            "kick": Shape("Kick", 1.0, 0.0, -1.0, ((65, 3), (350, -5), (3000, 15)), 0.2, 1.6, 0.6, 0.2),
            "snare": Shape("Snare", 1.0, -0.1, -1.0, ((190, 5), (800, -2), (4500, 4)), 0.35, 1.8, 0.9, 0.6),
            "hihat": Shape("HatClosed", 0.65, -0.45, 0.0, ((300, -6), (9000, 2)), 0.1, 1.0, 0.4, 0.1),
            **_with_toms(Shape("", 0.95, 0.0, -1.5, ((140, 3), (450, -4), (3500, 9)), 0.2, 1.5, 1.3, 0.5)),
            "crash": Shape("Crash", 0.75, -0.5, 0.0, ((300, -5), (7000, 2)), 0.25, 1.2, 2.4, 0.25),
            "crash2": Shape("Crash", 0.75, 0.5, -2.5, ((300, -5), (6000, 2)), 0.25, 1.2, 2.8, 0.25),
            "ride": Shape("Ride", 0.9, 0.6, 0.0, ((300, -4), (5000, 2)), 0.25, 2.0, 2.0, 0.15),
        },
    ),
    # Around-2000 nu metal: dry and tight, clicky kick, high cracking snare, scooped mids.
    "modern_rock": Style(
        "MODERN ROCK",
        Room(decay_s=0.35, gate_s=0.2, bright_hz=8000),
        {
            "kick": Shape("Kick", 1.0, 0.0, 0.0, ((55, 3), (300, -10), (4200, 21)), 0.1, 2.4, 0.3, 0.05),
            "snare": Shape("Snare", 1.0, 0.0, 2.0, ((220, 1), (600, -5), (5500, 12)), 0.25, 3.0, 0.35, 0.25),
            "hihat": Shape("HatClosed", 0.65, -0.4, 1.0, ((400, -9), (10000, 5)), 0.1, 1.3, 0.2, 0.0),
            **_with_toms(Shape("", 0.95, 0.0, -0.5, ((100, 3), (400, -8), (4000, 14)), 0.1, 2.0, 0.6, 0.12)),
            "crash": Shape("Crash", 0.7, -0.5, 1.0, ((400, -8), (9000, 5)), 0.3, 1.5, 1.8, 0.05),
            "crash2": Shape("Crash", 0.7, 0.5, -1.5, ((400, -8), (8000, 5)), 0.3, 1.5, 2.1, 0.05),
            "ride": Shape("Ride", 0.9, 0.6, 1.0, ((400, -7), (6000, 4)), 0.25, 2.2, 1.4, 0.0),
        },
    ),
}
SYNTH = "synth"
KIT_NAMES = (*STYLES, SYNTH)


def _fft_size(n: int) -> int:
    """Next power of two: odd lengths can make the transform many times slower."""
    return 1 << (n - 1).bit_length()


def _retune(x: np.ndarray, factor: float) -> np.ndarray:
    """Resample so the sound has ``factor`` times as many samples (higher = lower pitch)."""
    n = round(len(x) * factor)
    spectrum = np.fft.rfft(x)
    resized = np.zeros(n // 2 + 1, complex)
    keep = min(len(spectrum), len(resized))
    resized[:keep] = spectrum[:keep]
    return np.fft.irfft(resized, n) * (n / len(x))


def _equalise(x: np.ndarray, rate: int, bands: tuple[Band, ...]) -> np.ndarray:
    """Boost or cut about one octave around each band."""
    padded = _fft_size(len(x) + rate // 10)
    frequency = np.maximum(np.fft.rfftfreq(padded, 1 / rate), 1.0)
    gain_db = sum(db * np.exp(-((np.log2(frequency / hz) / 0.8) ** 2)) for hz, db in bands)
    return np.fft.irfft(np.fft.rfft(x, padded) * 10 ** (gain_db / 20), padded)[: len(x)]


def _squash(x: np.ndarray, rate: int, amount: float) -> np.ndarray:
    """Compress: raise the quiet tail relative to the attack."""
    half = round(0.01 * rate)
    total = np.concatenate([[0.0], np.cumsum(x**2)])
    index = np.arange(len(x))
    start, end = np.maximum(index - half, 0), np.minimum(index + half, len(x))
    level = np.sqrt(np.maximum((total[end] - total[start]) / (end - start), 0))
    return x * (level / level.max() + 0.03) ** -amount


@lru_cache(maxsize=16)
def _room_response(room: Room, rate: int, n: int) -> np.ndarray:
    """Spectrum of decaying noise for each ear, for transforms of length ``n``."""
    rng = np.random.default_rng(11)
    tail = round(room.decay_s * rate)
    envelope = 10 ** (-3 * np.arange(tail) / tail)
    frequency = np.fft.rfftfreq(n, 1 / rate)
    colour = 1 / np.sqrt(1 + (frequency / room.bright_hz) ** 4)
    colour = colour * frequency**2 / (frequency**2 + 200**2)  # Keep the bass tight
    ears = [np.fft.rfft(rng.standard_normal(tail) * envelope, n) * colour for _ in range(2)]
    return np.stack(ears, axis=1)


def _room_sound(x: np.ndarray, rate: int, room: Room) -> np.ndarray:
    """Stereo reverb: the sound convolved with decaying noise, different in each ear."""
    n = _fft_size(len(x) + round(room.decay_s * rate))
    spectrum = np.fft.rfft(x, n)[:, np.newaxis] * _room_response(room, rate, n)
    gate, release = round(room.gate_s * rate), round(0.08 * rate)
    length = max(len(x), gate + release)
    wet = np.fft.irfft(spectrum, n, axis=0)[:length]
    wet *= np.clip(1 - (np.arange(length) - gate) / release, 0, 1)[:, np.newaxis]
    return wet / np.abs(wet).max()


def shape_sound(x: np.ndarray, source_rate: int, rate: int, shape: Shape, room: Room) -> np.ndarray:
    """Apply a shape to one recording. Returns stereo float32 with a peak of ``shape.level``."""
    x = _retune(x, rate / source_rate * 2 ** (-shape.pitch / 12))
    x = _equalise(x, rate, shape.eq)
    x = _squash(x, rate, shape.squash)
    x = np.tanh(shape.drive * x / np.abs(x).max())
    x = x[: round(shape.length_s * rate)]
    fade = round(len(x) * 0.4)
    x[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    x /= np.abs(x).max()

    angle = (shape.pan + 1) * np.pi / 4  # Constant-power panning
    stereo = x[:, np.newaxis] * np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(2)
    if shape.room > 0:
        wet = shape.room * _room_sound(x, rate, room)
        wet[: len(stereo)] += stereo
        stereo = wet
    audible = np.flatnonzero(np.abs(stereo).max(axis=1) > 1e-4)
    stereo = stereo[: audible[-1] + 1]
    return (shape.level * stereo / np.abs(stereo).max()).astype(np.float32)


def _detune(sound: np.ndarray, semitones: float) -> np.ndarray:
    """A slightly higher or lower copy of a finished sound."""
    if semitones == 0:
        return sound
    at = np.arange(0, len(sound) - 1, 2 ** (semitones / 12))
    source = np.arange(len(sound))
    channels = [np.interp(at, source, channel) for channel in sound.T]
    return np.stack(channels, axis=1).astype(np.float32)


class SoundKit:
    """Ready-to-play sounds: for each drum, loudness layers with a few variants."""

    def __init__(self, title: str, sounds: dict[str, list[list[np.ndarray]]]) -> None:
        self.title = title
        self._sounds = sounds
        self._random = random.Random()

    def pick(self, sound: str, strength: float) -> np.ndarray:
        """Choose the recording for a hit of ``strength`` 0-1."""
        layers = self._sounds[sound]
        return self._random.choice(layers[min(len(layers) - 1, int(strength * len(layers)))])


def build_kit(name: str, folder: Path, rate: int) -> SoundKit:
    """Render every sound of a kit at the audio device's sample rate."""
    if name == SYNTH:
        sounds = {s: [[synth.render(s, rate)[:, np.newaxis]]] for s in synth.SOUNDS}
        return SoundKit("SYNTH", sounds)
    style = STYLES[name]
    sounds = {}
    for sound, shape in style.shapes.items():
        layers, source_rate = samples.load_layers(folder, shape.recording)
        shaped = [shape_sound(x, source_rate, rate, shape, style.room) for x in layers]
        sounds[sound] = [[_detune(x, semitones) for semitones in _VARIANTS] for x in shaped]
    return SoundKit(style.title, sounds)
