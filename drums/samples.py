"""Download and read recordings of a real drum kit.

The recordings are GMRockKit by Glen MacArthur and Sebastian Moors (a Pearl DX kit, five
loudness layers), part of the Hydrogen drum machine and licensed under the GPL. They are
downloaded once and not stored in this repository.
"""

from __future__ import annotations

import logging
import urllib.request
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_URL = "https://raw.githubusercontent.com/hydrogen-music/hydrogen/1.2.7/data/drumkits/GMRockKit/"
RECORDINGS = ("Kick", "Snare", "HatClosed", "Tom1", "Tom2", "TomFloor", "Crash", "Ride")
LAYERS = ("Softest", "Soft", "Med", "Hard", "Hardest")


def _files() -> list[str]:
    return [f"{name}-{layer}.wav" for name in RECORDINGS for layer in LAYERS]


def samples_available(folder: Path) -> bool:
    """True if every recording has been downloaded."""
    return all((folder / name).is_file() for name in _files())


def download_samples(folder: Path) -> None:
    """Fetch missing recordings. This is the only code in AirTouch that uses the internet."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in _files():
        target = folder / name
        if target.is_file():
            continue
        temporary = target.with_suffix(".part")
        with urllib.request.urlopen(_URL + name, timeout=30) as response:
            temporary.write_bytes(response.read())
        read_wav(temporary)  # Fails on a broken or unexpected file
        temporary.replace(target)
    log.info("Drum recordings ready in %s", folder)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit mono WAV file as floats in [-1, 1], with its sample rate."""
    with wave.open(str(path), "rb") as file:
        if file.getsampwidth() != 2 or file.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16-bit mono")
        data = np.frombuffer(file.readframes(file.getnframes()), np.int16)
        return data.astype(np.float64) / 32768, file.getframerate()


def load_layers(folder: Path, name: str) -> tuple[list[np.ndarray], int]:
    """All loudness layers of one recording, softest first, and their sample rate."""
    loaded = [read_wav(folder / f"{name}-{layer}.wav") for layer in LAYERS]
    return [samples for samples, _ in loaded], loaded[0][1]
