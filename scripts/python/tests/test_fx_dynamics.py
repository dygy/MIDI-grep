"""Per-bar dynamics added beside fx_automation.py: drum / lead level from the voice rendered alone, a closing lead
low-pass. Each is silent (the piece unchanged) when the original does not move beyond
the measurement noise. Synthetic signals only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import fx_automation as FX  # noqa: E402
import generate_dynamic_strudel as G  # noqa: E402
import voice_dynamics as VD  # noqa: E402

SR = 22050
BPM = 120.0
BAR = 2 * SR


def _bars(path: Path, gains) -> Path:
    rng = np.random.default_rng(0)
    one = rng.standard_normal(BAR) * 0.1
    sf.write(path, np.concatenate([one * g for g in gains]).astype(np.float32), SR)
    return path


def test_a_bar_the_render_plays_too_quiet_is_raised_and_the_rest_stay(tmp_path):
    stem = _bars(tmp_path / "stem.wav", [1, 1, 1, 2, 1, 1, 1, 1])
    solo = _bars(tmp_path / "solo.wav", [0.5] * 8)                   # the overall level is not a per-bar move
    m = VD.bar_multipliers(stem, solo, BPM, 8)
    assert m[3] == pytest.approx(2.0, rel=0.02)
    assert [v for i, v in enumerate(m) if i != 3] == [1.0] * 7


def test_a_render_that_follows_its_stem_gets_no_curve(tmp_path):
    stem = _bars(tmp_path / "stem.wav", [1, 0.5, 1, 2, 0, 1, 1, 1])
    solo = _bars(tmp_path / "solo.wav", [0.5, 0.25, 0.5, 1, 0, 0.5, 0.5, 0.5])
    assert VD.bar_multipliers(stem, solo, BPM, 8) is None


def test_the_generator_reads_a_drum_curve(tmp_path):
    f = tmp_path / "env.json"
    f.write_text(json.dumps({"bars": 2, "voices": {"drums": [1.5, 1.0]}}))
    assert G.load_env_correction(f, 2)["drums"] == [1.5, 1.0]


def _state(cuts, noise=0.1):
    return {"cutoff_hz": cuts, "noise_oct": noise}


def test_a_closing_sweep_below_the_static_filter_is_followed_only_when_asked():
    state = _state([8000] * 8 + [4000, 2000, 1200, 1200, 1200] + [8000] * 8)
    assert FX.lpf_bars(state, 6000) is None
    bars = FX.lpf_bars(state, 6000, close=True)
    assert bars[0] == bars[-1] == 6000
    assert bars[10] == 1200 and min(bars) == 1200


def test_a_bar_darker_than_typical_but_brighter_than_the_static_filter_keeps_it():
    assert FX.lpf_bars(_state([16000] * 8 + [8000] * 6), 6000, close=True) is None


def test_one_dark_bar_is_not_a_closing_sweep():
    assert FX.lpf_bars(_state([8000] * 8 + [1000, 1000] + [8000] * 8), 6000, close=True) is None


def test_curves_are_composed_onto_the_env_correction_the_piece_was_written_with(tmp_path):
    stems, pre = tmp_path, tmp_path / "vdyn"
    _bars(stems / "drums.wav", [1, 1, 2, 1])
    _bars(Path(f"{pre}.drums.wav"), [1, 1, 1, 1])
    _bars(stems / "melodic.wav", [1, 1, 1, 1])
    _bars(Path(f"{pre}.melodic.wav"), [1, 1, 1, 1])
    old = tmp_path / "best.env.json"
    old.write_text(json.dumps({"bars": 4, "clamp": [0.5, 2.0], "voices": {"drums": [1, 1, 0.8, 1], "bass": [1.1] * 4}}))
    doc = VD.env_with_curves(old, stems, pre, BPM, 4)
    assert doc["voices"]["drums"] == pytest.approx([1, 1, 1.6, 1], rel=0.02)
    assert doc["voices"]["bass"] == [1.1] * 4 and "lead" not in doc["voices"]


def test_no_env_is_written_when_no_voice_moves(tmp_path):
    pre = tmp_path / "vdyn"
    for p in (tmp_path / "drums.wav", Path(f"{pre}.drums.wav")):
        _bars(p, [1, 2, 1, 1])
    assert VD.env_with_curves(tmp_path / "none.json", tmp_path, pre, BPM, 4) is None


def _cmp(path, overall, section):
    path.write_text(json.dumps({"comparison": {"overall_similarity": overall, "section_aware_similarity": section}}))
    return path


def test_the_curves_are_kept_only_while_neither_score_drops_beyond_noise(tmp_path):
    before = _cmp(tmp_path / "a.json", 0.85, 0.85)
    assert VD.keeps(before, _cmp(tmp_path / "b.json", 0.847, 0.86), 0.005)
    assert not VD.keeps(before, _cmp(tmp_path / "c.json", 0.86, 0.84), 0.005)
