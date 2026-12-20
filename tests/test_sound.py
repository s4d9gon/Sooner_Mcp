"""Audio-lane tests with synthesised sound (no network, no whisper model needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sooner.sound import Options, analyze_audio


def _write_wav(path: Path, y: np.ndarray, sr: int = 16000) -> Path:
    import soundfile as sf

    sf.write(str(path), y.astype(np.float32), sr)
    return path


@pytest.fixture
def sfx_wav(tmp_path: Path) -> Path:
    """0.5 s silence + a sharp noise burst (impact) + a tonal beep + silence."""
    sr = 16000
    y = np.zeros(sr * 6, dtype=np.float32)
    # impact at 1.0 s: broadband decaying noise
    n = int(0.25 * sr)
    rng = np.random.default_rng(7)
    burst = rng.standard_normal(n).astype(np.float32) * np.exp(-np.linspace(0, 8, n))
    y[sr * 1: sr * 1 + n] += burst * 0.8
    # tonal beep at 3.0 s (harmonic → music-ish/tonal)
    t = np.arange(int(0.6 * sr)) / sr
    beep = (0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    y[sr * 3: sr * 3 + len(beep)] += beep
    # another impact at 5.0 s
    y[sr * 5: sr * 5 + n] += burst * 0.7
    return _write_wav(tmp_path / "sfx.wav", y, sr)


def test_detects_sound_events(sfx_wav: Path, tmp_path: Path):
    res = analyze_audio(sfx_wav, Options(whisper_enabled=False), duration=6.0)
    assert res.has_audio
    times = [e.t for e in res.events]
    # both impacts should be found near 1.0 s and 5.0 s (within 0.4 s)
    assert any(abs(t - 1.0) < 0.5 for t in times), times
    assert any(abs(t - 5.0) < 0.5 for t in times), times
    # shapes assigned
    assert all(e.label for e in res.events), res.events


def test_empty_audio(tmp_path: Path):
    p = tmp_path / "empty.wav"
    p.write_bytes(b"")
    res = analyze_audio(p, Options(whisper_enabled=False), duration=1.0)
    assert not res.has_audio
    assert res.notes


def test_no_audio_file(tmp_path: Path):
    res = analyze_audio(tmp_path / "missing.wav", Options(whisper_enabled=False), duration=1.0)
    assert not res.has_audio
