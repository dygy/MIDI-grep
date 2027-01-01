# @layer: unit
# @spec: 004-second-reference-track
# @regression
"""The synth drum machine is a calibrator-scored choice, not the palette's first name.

Defect: every brazilian_funk synth piece played RolandTR808; Tatuagem No Pescoco synth scored 0.829 there and 0.848 with
LinnDrum (kick tuned against each machine), while three of the machines whose bands match its drums stem best scored
0.13-0.16 lower - only a render tells. auto-calibrate.sh renders BEST once per other machine with a recorded kick and keeps
it only beyond the calibration noise. Stubbed driver, no render.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import drum_bank_trial as T  # noqa: E402
import generate_dynamic_strudel as G  # noqa: E402
import test_bass_shape_trial as H  # noqa: E402  (the stubbed auto-calibrate harness)
from test_bass_shape_trial import db  # noqa: E402,F401  (fixture)


def cmp(o, s):
    return {"comparison": {"overall_similarity": o, "section_aware_similarity": s}}


def test_candidates_are_the_recorded_machines_without_the_default(tmp_path):
    for n in ("RolandTR808_bd.wav", "LinnDrum_bd.wav", "RolandTR909_bd.wav", "LinnDrum_sd.wav"):
        (tmp_path / n).write_bytes(b"")
    assert T.candidates("brazilian_funk", tmp_path) == ["LinnDrum", "RolandTR909"]


def test_kept_only_beyond_noise_and_without_losing_sections():
    best = cmp(0.829, 0.842)
    assert T.better(best, cmp(0.848, 0.859), 0.005)
    assert not T.better(best, cmp(0.833, 0.860), 0.005)      # within noise
    assert not T.better(best, cmp(0.848, 0.830), 0.005)      # sections fall beyond noise


def test_generator_plays_the_given_machine():
    import argparse
    assert G.drum_bank(argparse.Namespace(drum_bank="LinnDrum", genre="brazilian_funk")) == "LinnDrum"
    assert G.drum_bank(argparse.Namespace(drum_bank="", genre="brazilian_funk")) == "RolandTR808"


GEN = H.STUB_GEN.replace('open(out, "w").write("shape=" + shape + "\\n")',
                         'bank = a[a.index("--drum-bank") + 1] if "--drum-bank" in a else "default"\n'
                         'open(out, "w").write("shape=" + shape + "\\nbank=" + bank + "\\n")')
CMP = r'''
import json, sys
bank = open(sys.argv[2]).read().split("bank=")[1].strip()
o = 0.84 if bank == "LinnDrum" else 0.80
print(json.dumps({"comparison": {"overall_similarity": o, "section_aware_similarity": o}}))
'''


def test_the_better_machine_becomes_best(db, tmp_path, monkeypatch):
    assert "--drum-bank" in GEN
    monkeypatch.setattr(H, "STUB_GEN", GEN)
    monkeypatch.setattr(H, "STUB_CMP", CMP)
    r, _, wd = H.drive(tmp_path, 0.80, 0.80, "--iters", "2", "--no-shape-trial", banks="on")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[bank] LinnDrum: overall=0.84" in r.stdout and "-> new BEST" in r.stdout, r.stdout
    assert (wd / "best.strudel").read_text().endswith("bank=LinnDrum\n")
    assert H.best_line(r).split()[1] == "overall=0.84" or "0.84" in H.best_line(r), H.best_line(r)
