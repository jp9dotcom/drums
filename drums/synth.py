"""Synthesised drum sounds, so no sample files or licences are needed."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_rng = np.random.default_rng(7)


def _time(seconds: float, rate: int) -> np.ndarray:
    return np.arange(round(seconds * rate)) / rate


def _noise(n: int, rate: int, low_hz: float, high_hz: float) -> np.ndarray:
    """White noise limited to a frequency band, with a peak of 1."""
    spectrum = np.fft.rfft(_rng.standard_normal(n))
    frequency = np.fft.rfftfreq(n, 1 / rate)
    spectrum[(frequency < low_hz) | (frequency > high_hz)] = 0
    noise = np.fft.irfft(spectrum, n)
    return noise / np.abs(noise).max()


def _sweep(t: np.ndarray, start_hz: float, end_hz: float, fall_s: float) -> np.ndarray:
    """Sine whose pitch falls quickly, like a struck drum skin."""
    frequency = end_hz + (start_hz - end_hz) * np.exp(-t / fall_s)
    return np.sin(2 * np.pi * np.cumsum(frequency) * (t[1] - t[0]))


def _metal(t: np.ndarray, base_hz: float) -> np.ndarray:
    """Clashing partials, giving cymbals their metallic ring."""
    ratios = (1.0, 1.342, 1.2312, 1.6532, 1.9523, 2.1523)
    return sum(np.sin(2 * np.pi * base_hz * r * t) for r in ratios) / len(ratios)


def kick(rate: int) -> np.ndarray:
    """Bass drum."""
    t = _time(0.5, rate)
    click = _noise(len(t), rate, 1500, 6000) * np.exp(-t / 0.004)
    return _sweep(t, 170, 52, 0.035) * np.exp(-t / 0.14) + 0.25 * click


def snare(rate: int) -> np.ndarray:
    """Snare drum."""
    t = _time(0.35, rate)
    body = _sweep(t, 260, 185, 0.02) * np.exp(-t / 0.06)
    return 0.6 * body + 0.8 * _noise(len(t), rate, 1200, 11000) * np.exp(-t / 0.08)


def hihat(rate: int) -> np.ndarray:
    """Closed hi-hat."""
    t = _time(0.15, rate)
    return (_noise(len(t), rate, 7000, 16000) + 0.4 * _metal(t, 5200)) * np.exp(-t / 0.028)


def tom(rate: int) -> np.ndarray:
    """High tom."""
    t = _time(0.5, rate)
    return _sweep(t, 240, 150, 0.05) * np.exp(-t / 0.15)


def tom2(rate: int) -> np.ndarray:
    """Middle tom."""
    t = _time(0.6, rate)
    return _sweep(t, 195, 118, 0.055) * np.exp(-t / 0.18)


def floor_tom(rate: int) -> np.ndarray:
    """Low tom."""
    t = _time(0.7, rate)
    return _sweep(t, 150, 88, 0.06) * np.exp(-t / 0.22)


def crash(rate: int) -> np.ndarray:
    """Crash cymbal."""
    t = _time(1.8, rate)
    return (_noise(len(t), rate, 3500, 15000) + 0.35 * _metal(t, 3100)) * np.exp(-t / 0.45)


def crash2(rate: int) -> np.ndarray:
    """Second crash cymbal, larger and darker."""
    t = _time(2.2, rate)
    return (_noise(len(t), rate, 2500, 12000) + 0.35 * _metal(t, 2500)) * np.exp(-t / 0.6)


def ride(rate: int) -> np.ndarray:
    """Ride cymbal: a clear ping over a quiet wash."""
    t = _time(1.5, rate)
    ping = _metal(t, 3400) * np.exp(-t / 0.3)
    return ping + 0.25 * _noise(len(t), rate, 5000, 14000) * np.exp(-t / 0.5)


SOUNDS: dict[str, Callable[[int], np.ndarray]] = {
    "kick": kick,
    "snare": snare,
    "hihat": hihat,
    "tom": tom,
    "tom2": tom2,
    "floor_tom": floor_tom,
    "crash": crash,
    "crash2": crash2,
    "ride": ride,
}


def render(name: str, rate: int) -> np.ndarray:
    """Return a sound as mono float32 with a peak of 1 and a click-free end."""
    sound = SOUNDS[name](rate)
    fade = min(len(sound), round(0.01 * rate))
    sound[-fade:] *= np.linspace(1, 0, fade)
    return (sound / np.abs(sound).max()).astype(np.float32)
