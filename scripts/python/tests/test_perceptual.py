"""perceptual.py: the MERT similarity reported beside the score (comparison.perceptual), never part of it.

Why (owner, 2026-12-31): a piece at 0.85 was not recognised as its song. Swapping a render's melody for another song's
costs the score 0.26-0.31 of the own-vs-other-song gap, MERT layer 6 0.57-0.65. The model itself is replaced by a stub
here (no download in tests): an embedder maps a window of audio to (blocks, dim).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("librosa")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_audio as CA  # noqa: E402
import diagnose as D  # noqa: E402
import perceptual as P  # noqa: E402

SR = 1000
ROOT = Path(__file__).resolve().parents[1]


def embed(y):
    """One vector per 0.5 s block: its samples (so only the same audio at the same time scores 1)."""
    n = SR // 2
    return np.stack([y[i:i + n] for i in range(0, len(y) - n + 1, n)])


def noise(seconds, seed=0):
    return np.random.RandomState(seed).randn(int(seconds * SR)).astype(np.float32)


@pytest.mark.parametrize("lag_s", [0.0, 0.3, -0.3])
def test_lag_aligns_the_render(lag_s):
    y = noise(12, 1)
    n = int(abs(lag_s) * SR)
    # lag > 0: the render's events come earlier (original time t = render time t - lag), as compare_audio reports it
    rend = y[n:] if lag_s > 0 else np.concatenate([noise(abs(lag_s), 2), y])
    r = P.similarity(y, rend, SR, 2.0, lag_s, embed, center=None)
    assert r["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert r["windows"] >= 4


def test_other_audio_scores_low_and_center_is_subtracted():
    y, z = noise(12, 1), noise(12, 3)
    assert P.similarity(y, z, SR, 2.0, 0.0, embed, center=None)["similarity"] < 0.2
    off = np.full(SR // 2, 50.0, dtype=np.float32)
    shifted = P.similarity(y, z, SR, 2.0, 0.0, lambda w: embed(w) + off, center=off)
    assert shifted["similarity"] < 0.2 and shifted["raw"] > 0.99


def test_no_common_window_is_an_error():
    with pytest.raises(ValueError):
        P.similarity(noise(1), noise(1), SR, 2.0, 0.0, embed, center=None)


def test_compare_reports_an_error_without_the_model(tmp_path, monkeypatch):
    import soundfile as sf
    for name in ("o.wav", "r.wav"):
        sf.write(tmp_path / name, noise(4), SR)

    def absent():
        raise OSError("model not in the local cache")

    monkeypatch.setattr(P, "Mert", absent)
    r = P.compare(tmp_path / "o.wav", tmp_path / "r.wav", tempo=120.0, lag_s=0.0, duration=4)
    assert "model not in the local cache" in r["error"] and "similarity" not in r


def test_center_file_matches_the_model():
    meta = json.loads((ROOT / "data" / "mert_center.json").read_text())
    assert meta["revision"] == P.REVISION and meta["layer"] == P.LAYER and len(meta["center"]) == 768


def test_flag_adds_the_field_and_leaves_the_score(tmp_path, monkeypatch):
    import soundfile as sf
    t = np.arange(22050 * 12) / 22050
    y = (np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(np.float32)
    sf.write(tmp_path / "o.wav", y, 22050)
    sf.write(tmp_path / "r.wav", y * 0.5, 22050)
    seen = {}

    def fake(original, rendered, **kw):
        seen.update(kw)
        return {"similarity": 0.5}

    monkeypatch.setattr(P, "compare", fake)
    monkeypatch.setenv("MIDIGREP_COMPARE_CACHE", "0")
    out = {}
    for name, flag in (("a", []), ("b", ["--perceptual"])):
        argv = ["compare_audio.py", str(tmp_path / "o.wav"), str(tmp_path / "r.wav"), "-j", "-o",
                str(tmp_path / f"{name}.json"), *flag]
        monkeypatch.setattr(sys, "argv", argv)
        CA.main()
        out[name] = json.loads((tmp_path / f"{name}.json").read_text())["comparison"]
    assert "perceptual" not in out["a"]
    assert out["b"].pop("perceptual") == {"similarity": 0.5}
    assert out["b"] == out["a"]
    assert seen["lag_s"] == out["a"]["temporal"]["lag_seconds"] and seen["tempo"] > 0


def test_diagnosis_shows_it_without_flagging(tmp_path):
    v = tmp_path / "t" / "v001"
    v.mkdir(parents=True)
    comp = {"generation_mode": "synth", "original": {"rhythm": {"tempo": 120.0}},
            "rendered": {"rhythm": {"tempo": 120.0}},
            "comparison": {"overall_similarity": 0.9, "section_aware_similarity": 0.9,
                           "perceptual": {"similarity": 0.412, "raw": 0.7}}}
    (v / "comparison.json").write_text(json.dumps(comp))
    (tmp_path / "t" / "metadata.json").write_text(json.dumps({"bpm": 120.0}))
    d = D.diagnose(v, refs_path=tmp_path / "none.json")
    assert d["perceptual"]["similarity"] == 0.412 and d["red_count"] == 0
    assert "perceptual 0.412" in D.render_text(d)
