import json

import numpy as np

import bass_dynamics as BD
import calibrate_dynamic as CD
import calibrate_loop as CL

SR = 8000
BPM = 120.0   # one bar = 2 s


def test_notes_windows_follow_bar_positions_and_grid_phase():
    got = BD.notes([["c2 ~ e2@2"], ["~ d2 ~ ~"]], BPM, late=0.01)
    assert [n[0] for n in got] == ["0:36", "24:38", "48:40"]
    assert got[0][1:] == [0.02, 0.52]
    assert got[2][1:] == [1.02, 2.02]


def test_velocity_bars_mirror_the_note_bars():
    assert BD.velocity_bars(["c2 ~@2 e2", "~"], {"0:36": 0.5}) == ["0.5 ~@2 1", "~"]
    assert BD.velocity_bars(["c2"], {"0:50": 2.0}) is None


def test_measured_ratio_moves_each_note_towards_the_stem():
    notes = BD.notes([["c2 c2 c2 c2"]], BPM)
    t = np.arange(2 * SR) / SR
    tone = np.sin(2 * np.pi * 65 * t)
    stem = tone * np.repeat([0.5, 0.5, 1.0, 0.25], SR // 2)
    r = BD.ratios(stem, tone * 0.5, SR, notes)
    vel = BD.compose(None, r, 0.25, 4.0)
    assert np.allclose([vel[k] for k in ("0:36", "24:36", "48:36", "72:36")], [1.0, 1.0, 2.0, 0.5], atol=0.02)
    # a second round with a matching render leaves them where they are
    again = BD.compose(vel, BD.ratios(stem, stem * 3, SR, notes), 0.25, 4.0)
    assert np.allclose(list(again.values()), list(vel.values()), atol=0.02)


def _solo(tmp_path, notes, sig="abc"):
    p = tmp_path / "solo.json"
    p.write_text(json.dumps({"sig": sig, "notes": notes}))
    return p


def test_env_correction_carries_the_notes_and_holds_the_bass_curve(tmp_path):
    env = {"bars": 2, "voices": {"bass": [1.7, 0.6]}}
    solo = _solo(tmp_path, {"0:36": 1.0, "24:36": 1.0, "48:36": 2.0, "72:36": 0.5})
    CD.add_bass_notes(env, solo, {"voices": {"bass": [1.2, 1.1]}})
    assert env["voices"]["bass"] == [1.2, 1.1]
    assert env["bass_notes"]["vel"]["48:36"] == 2.0
    # another material's correction is never composed onto
    other = {"bars": 2, "voices": {"bass": [1.0, 1.0]}}
    CD.add_bass_notes(other, _solo(tmp_path, {}, sig="zzz"), env)
    assert "bass_notes" not in other


def test_blend_env_blends_note_multipliers_geometrically():
    used = {"voices": {}, "bass_notes": {"sig": "a", "vel": {"0:36": 1.0}}}
    new = {"voices": {}, "clamp": [0.5, 2.0], "bass_notes": {"sig": "a", "vel": {"0:36": 2.0}}}
    assert abs(CL.blend_env(used, new, 0.5)["bass_notes"]["vel"]["0:36"] - 2 ** 0.5) < 1e-3
