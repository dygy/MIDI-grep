# @layer: unit
# @spec: 004-second-reference-track
"""Knob optimizer (auto-calibrate.sh --optimize N, optimize_knobs.py): searches the calibrator's knobs from the loop's
BEST and may only ever replace it with a render that is better beyond calibration noise. No render."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent
AUTO = SCRIPTS.parent / "auto-calibrate.sh"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibrate_loop as CL  # noqa: E402
import optimize_knobs as OK  # noqa: E402
import test_calibrate_loop as TCL  # noqa: E402  (calibrator / gate stubs)

START = [1.3, 0.8, 0.6, 9000, 2.5, 2.3, 385, 500, 0.7, 0.42, 0, 0]
GEN = {"bass_lpf": 385, "bass_lpf_analysis": 603, "bass_note_max_hz": 131.0, "lead_hpf": 500,
       "lead_note_min_hz": 130.8, "sub_up_max": 1}


def test_box_holds_master_gain_and_synth_levers_in_sample_mode():
    names = {d.name for d in OK.build_dims(START, "sample-instrument", GEN)}
    assert names == {"bass_mult", "sub_gain", "cal_lead", "lead_lpf", "hat_gain", "sub_up"}
    synth = {d.name for d in OK.build_dims(START, "synth", GEN)}
    assert synth == names | {"bass_lpf", "lead_hpf", "kick_boom", "drum_lpf", "lead_clip"}
    assert "master_gain" not in synth


def test_box_respects_the_calibrators_limits_and_contains_the_start():
    dims = {d.name: d for d in OK.build_dims(START, "synth", GEN)}
    assert (dims["lead_lpf"].lo, dims["lead_lpf"].hi) == (3500, 9000)
    assert dims["cal_lead"].lo >= 0.4 and dims["cal_lead"].hi <= 3.0
    assert dims["bass_lpf"].lo == 262 and dims["bass_lpf"].hi == 603     # 2x top bass note .. the analysis cutoff
    assert all(d.lo <= d.start <= d.hi for d in dims.values())


def test_refused_octave_sine_and_unmeasured_boom_are_not_searched():
    knobs = [*START[:8], 0, 0, 0, 0]
    names = {d.name for d in OK.build_dims(knobs, "synth", {**GEN, "sub_up_max": 0})}
    assert "sub_up" not in names and "kick_boom" not in names


def test_untouched_knobs_keep_their_exact_value():
    dims = OK.build_dims(START, "synth", GEN)
    u = np.array([d.encode(d.start) for d in dims])
    assert OK.knobs_at(u, dims, START) == START                          # 0 = open / generator default stays 0


def row(tag: str, overall: float, sa: float, floor: float = 0.85, sa_floor: float = 0.84) -> CL.Row:
    m = min(overall - floor, sa - sa_floor)
    gate = f"{m:.4f} {'PASS' if m >= 0 else 'FAIL'} {overall:.4f} {sa:.4f} {floor:.4f} {sa_floor:.4f}"
    return CL.Row(f"{tag}\t{overall}\t{m:.4f}\t{gate}\t\t-\t{sa}\t-\t1\tstem")


def test_winner_needs_more_than_noise():
    assert OK.winner([row("opt_0", 0.860, 0.860), row("opt_1", 0.864, 0.864)], 0.005).tag == "opt_0"
    assert OK.winner([row("opt_0", 0.860, 0.860), row("opt_1", 0.867, 0.866)], 0.005).tag == "opt_1"


def test_a_gate_flip_inside_noise_is_not_a_gain():
    # SOLTEIRA A/B: -0.0004 FAIL -> +0.0002 PASS (+0.0006) became BEST and then blocked the +0.003 found later
    assert OK.winner([row("opt_0", 0.8496, 0.8537), row("opt_1", 0.8502, 0.8533)], 0.005).tag == "opt_0"


def test_winner_never_trades_a_pass_for_a_fail_or_one_score_for_the_other():
    assert OK.winner([row("opt_0", 0.860, 0.860), row("opt_1", 0.90, 0.83)], 0.005).tag == "opt_0"
    # binding floor gains 0.008, section-aware loses 0.03: the mean of the two drops beyond noise
    assert OK.winner([row("opt_0", 0.852, 0.900), row("opt_1", 0.860, 0.870)], 0.005).tag == "opt_0"


def test_search_improves_a_smooth_objective_within_budget_and_is_reproducible():
    target = np.array([0.8, 0.2, 0.7, 0.3, 0.6, 0.4])

    def f(u: np.ndarray) -> float:
        return float(-((u - target) ** 2).sum()) * 0.1

    x0 = np.full(6, 0.5)
    seen: list[float] = []
    for _ in range(30):
        u = OK.next_point(x0, f(x0), seen, 0.001)
        assert u.shape == x0.shape and (u >= 0).all() and (u <= 1).all()
        seen.append(f(u))
    assert max(seen) > f(x0) + 0.01, max(seen)
    assert np.array_equal(OK.next_point(x0, f(x0), seen, 0.001), OK.next_point(x0, f(x0), seen, 0.001))


# ---------------------------------------------------------------- the driver (stubs)
STUB_GEN = r'''
import json, sys
a = sys.argv[1:]
open(a[a.index("--out") + 1], "w").write(a[a.index("--cal-lead") + 1])
print(json.dumps({"bass_lpf": 385, "bass_lpf_analysis": 603, "bass_note_max_hz": 131.0, "lead_hpf": 500,
                  "lead_note_min_hz": 130.8, "sub_up": float(a[a.index("--sub-up") + 1]), "sub_up_max": 1}))
'''
STUB_REC = '#!/bin/bash\ns="$1"; while [ $# -gt 0 ]; do [ "$1" = "-o" ] && cp "$s" "$2"; shift; done\n'
STUB_CMP = r'''
import json, os, sys
cl = float(open(sys.argv[2]).read())
o = 0.80 + float(os.environ["SLOPE"]) * (1.0 - cl)          # less cal-lead scores higher when SLOPE > 0
print(json.dumps({"comparison": {"overall_similarity": o, "section_aware_similarity": o}}))
'''


def drive(tmp_path, slope: float, *args):
    wd = tmp_path / "work"
    for n, body in {"gen.py": STUB_GEN, "cmp.py": STUB_CMP, "cal.py": TCL.STUB_CAL, "gate.py": TCL.STUB_GATE}.items():
        (tmp_path / n).write_text(body)
    (tmp_path / "rec.sh").write_text(STUB_REC)
    stems = tmp_path / "stems"
    (stems / "sample_pack").mkdir(parents=True, exist_ok=True)
    (stems / "instrumental.wav").write_text("x")
    env = {"PATH": "/usr/bin:/bin", "AC_PY": sys.executable, "AC_GEN": str(tmp_path / "gen.py"),
           "AC_CMP": str(tmp_path / "cmp.py"), "AC_CAL": str(tmp_path / "cal.py"), "AC_GATE": str(tmp_path / "gate.py"),
           "AC_REC": str(tmp_path / "rec.sh"), "AC_NODE": "/bin/bash", "AC_SETTLE_S": "0", "AC_PGREP": "false",
           "AC_RECORDER_WAIT_S": "0", "AC_REF": str(stems / "instrumental.wav"), "AC_NOISE": "0.005", "SLOPE": str(slope)}
    r = subprocess.run(["/bin/bash", "-u", str(AUTO), "--stems", str(stems), "--base", "http://x/", "--mode", "synth",
                        "--start", "0.4 0.7 1.0 5000 0.1 0.6", "--iters", "1", "--workdir", str(wd), "--no-mix-dynamics", *args],
                       capture_output=True, text=True, env=env, timeout=300)
    return r, wd


def test_off_by_default(tmp_path):
    r, wd = drive(tmp_path, 0.1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[optimize]" not in r.stdout and not (wd / "optimize.tsv").exists()


def test_driver_renders_the_budget_and_keeps_a_better_piece_as_best(tmp_path):
    r, wd = drive(tmp_path, 0.1, "--optimize", "12")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [ln.split("\t") for ln in (wd / "optimize.tsv").read_text().splitlines()]
    assert [x[0] for x in rows] == [f"opt_{i}" for i in range(13)]
    best = [ln for ln in r.stdout.splitlines() if ln.startswith("BEST:")][0]
    assert best.split()[1].startswith("opt_") and best.split()[1] != "opt_0", r.stdout
    cal_lead = float(best.split("params: ")[1].split()[2])
    assert cal_lead < 1.0 and float((wd / "best.strudel").read_text()) == cal_lead     # piece and knobs agree


def test_driver_keeps_the_loop_best_when_nothing_beats_it(tmp_path):
    r, wd = drive(tmp_path, 0.0, "--optimize", "6")
    assert r.returncode == 0, r.stdout + r.stderr
    best = [ln for ln in r.stdout.splitlines() if ln.startswith("BEST:")][0]
    assert best.split()[1] == "cal1" and "params: 0.4 0.7 1.0 5000 0.1 0.6" in best, best
