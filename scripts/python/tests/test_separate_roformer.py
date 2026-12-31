"""MIDIGREP_SEPARATOR=roformer-sw (separate_roformer.py): 6 model stems -> our 4, unity sum, and the worker's undone input gain."""
from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import separate_roformer as S  # noqa: E402
import roformer_worker as W  # noqa: E402

SIX = ("vocals", "drums", "bass", "guitar", "piano", "other")


def _six(wav):
    rng = np.random.default_rng(3)
    return {n: (rng.standard_normal(wav.shape) * 0.05).astype(np.float32) for n in SIX}


def test_guitar_and_piano_join_melodic_and_stems_sum_to_the_mix():
    rng = np.random.default_rng(1)
    wav = (rng.standard_normal((2, 20000)) * 0.2).astype(np.float32)
    raw = _six(wav)
    stems = S.separate_roformer(wav, apply_fn=lambda _: raw)
    assert set(stems) == {"vocals", "drums", "bass", "melodic"}
    assert np.array_equal(stems["vocals"], raw["vocals"])
    assert np.abs(sum(stems.values()) - wav).max() < 1e-5
    # an exact model (stems already sum to the mix) passes through untouched: melodic = guitar + piano + other
    exact = sum(raw.values())
    out = S.separate_roformer(exact, apply_fn=lambda _: raw)
    assert np.allclose(out["melodic"], raw["guitar"] + raw["piano"] + raw["other"], atol=1e-5)


def test_worker_returns_stems_at_the_input_level(tmp_path, monkeypatch):
    """The model is fed at its input ceiling; the gain is undone so the stems stay at unity."""
    seen = {}

    class Separator:
        def __init__(self, **_):
            self.model_instance = self

        def load_model(self, name):
            seen["model"] = name

        def demix(self, mix, override_model_segment_size):
            seen["peak"] = float(np.abs(mix).max())
            return {"Vocals": mix * 0.25, "drums": mix * 0.75}

    pkg, mod = types.ModuleType("audio_separator"), types.ModuleType("audio_separator.separator")
    mod.Separator = Separator
    monkeypatch.setitem(sys.modules, "audio_separator", pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", mod)
    wav = np.array([[1.5, -0.5, 0.0], [0.3, 0.2, -1.0]], dtype=np.float32)
    np.save(tmp_path / "mix.npy", wav)
    monkeypatch.setattr(sys, "argv", ["w", str(tmp_path / "mix.npy"), str(tmp_path / "out.npz")])
    W.main()
    with np.load(tmp_path / "out.npz") as out:
        assert np.allclose(out["vocals"] + out["drums"], wav, atol=1e-6)
    assert seen == {"model": W.MODEL, "peak": pytest.approx(W.INPUT_PEAK)}


def test_missing_venv_is_an_error_not_a_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("MIDIGREP_ROFORMER_PYTHON", str(tmp_path / "nope"))
    with pytest.raises(RuntimeError, match="requirements-roformer"):
        S.separate_roformer(np.zeros((2, 100), dtype=np.float32))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="the CLI decodes the input with ffmpeg")
def test_cli_writes_the_four_stems_of_separate_py(tmp_path, monkeypatch):
    """Same arguments and file names as separate.py, so the Go side only swaps the script."""
    import soundfile as sf
    wav = (np.random.default_rng(2).standard_normal((2, 4410)) * 0.1).astype(np.float32)
    sf.write(tmp_path / "in.wav", wav.T, 44100, subtype="FLOAT")
    monkeypatch.setattr(S, "_apply_roformer", _six)
    monkeypatch.setattr(sys, "argv", ["s", str(tmp_path / "in.wav"), str(tmp_path / "out"), "--mode", "full",
                                      "--quality", "normal"])
    S.main()
    total = sum(sf.read(tmp_path / "out" / f"{n}.wav", dtype="float32")[0] for n in ("melodic", "bass", "drums", "vocals"))
    assert np.abs(total.T - wav).max() < 1e-4
