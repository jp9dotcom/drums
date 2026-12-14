"""Tests for sound shaping and kit selection, using a generated test recording."""

from pathlib import Path

import numpy as np
import pytest

from drums.samples import LAYERS, RECORDINGS, read_wav, samples_available
from drums.soundkits import KIT_NAMES, STYLES, SYNTH, Shape, build_kit, shape_sound
from drums.synth import SOUNDS

RATE = 48000
ROOM = STYLES["arena_rock"].room


def write_wav(path: Path, hz: float, level: float) -> None:
    import wave

    t = np.arange(8820) / 44100
    data = (level * 32767 * np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.05)).astype(np.int16)
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 44100, 0, "NONE", "NONE"))
        file.writeframes(data.tobytes())


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("recordings")
    assert not samples_available(path)
    for i, name in enumerate(RECORDINGS):
        for j, layer in enumerate(LAYERS):
            write_wav(path / f"{name}-{layer}.wav", 200 + 100 * i, 0.2 * (j + 1))
    return path


def peak_hz(sound: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(sound[:, 0], 4 * RATE))
    return float(np.argmax(spectrum)) / 4


@pytest.mark.parametrize("name", KIT_NAMES)
def test_every_kit_has_clean_sounds_for_every_drum(name: str, folder: Path) -> None:
    assert samples_available(folder)
    kit = build_kit(name, folder, RATE)
    for sound in SOUNDS:
        for strength in (0.0, 0.5, 1.0):
            data = kit.pick(sound, strength)
            assert data.dtype == np.float32 and data.shape[1] in (1, 2)
            assert np.isfinite(data).all()
            assert 0.3 < np.abs(data).max() <= 1.0001
            assert np.abs(data[-1]).max() < 0.01  # No click at the end


def test_rock_kits_define_every_drum() -> None:
    for style in STYLES.values():
        assert set(style.shapes) == set(SOUNDS)
    assert SYNTH in KIT_NAMES


def test_pitch_is_kept_across_sample_rates_and_can_be_changed(folder: Path) -> None:
    x, source_rate = read_wav(folder / "Kick-Hard.wav")
    same = shape_sound(x, source_rate, RATE, Shape("Kick"), ROOM)
    octave = shape_sound(x, source_rate, RATE, Shape("Kick", pitch=12), ROOM)
    assert peak_hz(same) == pytest.approx(200, abs=5)
    assert peak_hz(octave) == pytest.approx(400, abs=10)


def test_pan_and_room(folder: Path) -> None:
    x, source_rate = read_wav(folder / "Snare-Hard.wav")
    left = shape_sound(x, source_rate, RATE, Shape("Snare", pan=-0.8), ROOM)
    assert np.abs(left[:, 0]).max() > 3 * np.abs(left[:, 1]).max()
    wet = shape_sound(x, source_rate, RATE, Shape("Snare", room=0.6), ROOM)
    assert len(wet) > len(left)
