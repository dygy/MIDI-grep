# @layer: unit
# @spec: 003-editable-strudel-generation
# @regression
"""Sub-audible noise must not change a score; silence where the original plays must cost.

Before: a frame counted in mel/chroma correlation when both sides had any spread across bins, so a digitally
silent render frame was skipped while the same frame with 1-LSB noise counted at corr ~ -0.08 (Enter bass
mel_corr 0.54 vs 0.96 on the same sound, false RED flags).

Run: scripts/python/.venv/bin/python -m pytest scripts/python/tests/test_temporal_activity.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

soundfile = pytest.importorskip("soundfile")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare_audio  # noqa: E402

SR = 22050
NOISE = 0.005   # eval/thresholds.yaml calibration_noise


def _song(seed: int) -> np.ndarray:
    """16 s: one-second notes, the second half of every other second silent; faint hiss (-75 dBFS) in the gaps
    of the original, as a separated stem has."""
    t = np.arange(SR) / SR
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(16):
        f = 110.0 * 2 ** ((i * 5 % 12) / 12)
        y = sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 5)) * 0.2 * np.exp(-2 * t)
        if i % 2:
            y[SR // 2:] = rng.standard_normal(SR - SR // 2) * 10 ** (-75 / 20)
        parts.append(y)
    return np.concatenate(parts)


def _render(orig: np.ndarray) -> np.ndarray:
    """The same notes, digitally silent where the original only hisses."""
    y = orig.copy()
    y[np.abs(y) < 1e-3] = 0.0
    for i in range(1, 16, 2):
        y[i * SR + SR // 2:(i + 1) * SR] = 0.0
    return y


def _write(path: Path, y: np.ndarray) -> Path:
    soundfile.write(path, y, SR, subtype="PCM_16")
    return path


def _dither(y: np.ndarray) -> np.ndarray:
    return y + np.random.default_rng(7).integers(-1, 2, len(y)) / 32768


@pytest.fixture()
def score(tmp_path, monkeypatch):
    monkeypatch.setenv("MIDIGREP_COMPARE_CACHE", "0")
    orig = _write(tmp_path / "orig.wav", _song(1))

    def run(name: str, y: np.ndarray) -> dict:
        return compare_audio.compare_audio(str(orig), str(_write(tmp_path / f"{name}.wav", y)))["comparison"]
    return run


def test_one_lsb_dither_does_not_change_the_score(score):
    render = _render(_song(1))
    clean, dithered = score("clean", render), score("dithered", _dither(render))
    for key in ("mel_corr", "chroma_corr", "temporal_similarity"):
        assert dithered["temporal"][key] == pytest.approx(clean["temporal"][key], abs=NOISE), key
    assert dithered["overall_similarity"] == pytest.approx(clean["overall_similarity"], abs=NOISE)


def test_separator_hiss_under_a_silent_render_costs_almost_nothing(score):
    assert score("clean", _render(_song(1)))["temporal"]["mel_corr"] > 0.9


def test_silence_where_the_original_plays_scores_lower(score):
    full = _render(_song(1))
    holed = full.copy()
    holed[4 * SR:12 * SR] = 0.0
    whole, cut = score("whole", full), score("holed", holed)
    for key in ("mel_corr", "chroma_corr"):
        assert cut["temporal"][key] < whole["temporal"][key] - 0.2, key


def test_both_silent_frames_weigh_nothing():
    y = np.concatenate([_song(1)[:SR], np.zeros(SR)]).astype(np.float32)
    frames = compare_audio.compute_temporal_frames(y, y)
    assert frames["weight"][-20:].max() == 0.0 and frames["weight"][:20].min() > 0.0
