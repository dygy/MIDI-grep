# @layer: integration
# @regression
"""Issue #14: editable-pipeline.sh stage 8 re-analysed the wav stage 7 had just scored. ``compare_audio.py --reuse-from``
(compare_reuse.py) accepts an earlier analysis only when its provenance equals the current inputs'.

  * unit: the decision refuses on EVERY differing identity key (original / rendered / control bytes, window, config, code
    version), on a missing provenance, a payload without a comparison, a failed chance control;
  * CLI (2-second synthetic wavs, real compare_audio.py): identical inputs -> REUSED (a planted marker in the earlier
    JSON survives, so nothing was recomputed); any changed input -> recomputed (the marker is gone);
  * a replay is still refused before anything is reused or scored (exit 3, no comparison), reuse file or not;
  * the editability verdict is stamped fresh, never copied from the reused file.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

soundfile = pytest.importorskip("soundfile")

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
import compare_reuse as R   # noqa: E402

COMPARE = SCRIPTS / "compare_audio.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "editability"
FAIL_FIXTURE = FIXTURES / "v012_loop_replay.strudel"
PASS_FIXTURE = FIXTURES / "v023_minus_vocal.strudel"
SR = 22050


def _wav(path: Path, f0: float, seed: int, seconds: float = 2.0) -> Path:
    t = np.arange(int(seconds * SR)) / SR
    rng = np.random.default_rng(seed)
    y = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 8 * f0 * t) + 0.02 * rng.standard_normal(t.size)
    soundfile.write(str(path), y.astype(np.float32), SR)
    return path


@pytest.fixture()
def files(tmp_path) -> dict[str, Path]:
    return {"orig": _wav(tmp_path / "orig.wav", 110, 1), "rend": _wav(tmp_path / "rend.wav", 115, 2),
            "ctrl": _wav(tmp_path / "ctrl.wav", 150, 3), "dir": tmp_path}


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(COMPARE), *args], capture_output=True, text=True, timeout=300,
                          cwd=str(SCRIPTS))


def _first(files, *extra) -> dict:
    """What stage 7 does: compare, no --strudel, JSON to a file."""
    out = files["dir"] / "best.cmp.json"
    p = _cli(str(files["orig"]), str(files["rend"]), "-d", "2", "-j", *extra)
    assert p.returncode == 0, p.stderr[-2000:]
    out.write_text(p.stdout)
    return json.loads(p.stdout)


# ------------------------------------------------------------------ unit: the decision
def _prov(**over) -> dict:
    p = {"code": "c1", "original_sha": "o", "rendered_sha": "r", "control_sha": "k", "duration": 135.5,
         "config_sha": None}
    p.update(over)
    return p


def _cand(prov: dict | None = None, **over) -> dict:
    d = {"comparison": {"overall_similarity": 0.8, "chance": {"overall": 0.5}}, "provenance": prov or _prov()}
    d.update(over)
    return d


def test_identical_provenance_is_reusable():
    assert R.mismatch(_cand(), _prov()) is None


@pytest.mark.parametrize("key,value", [
    ("code", "c2"), ("original_sha", "o2"), ("rendered_sha", "r2"), ("control_sha", "k2"), ("control_sha", None),
    ("duration", 135.0), ("config_sha", "cfg"),
])
def test_any_differing_input_refuses_reuse(key, value):
    assert R.mismatch(_cand(), _prov(**{key: value})) == f"{key} differs"


def test_control_requested_but_candidate_had_none_refuses():
    assert R.mismatch(_cand(_prov(control_sha=None)), _prov()) == "control_sha differs"


@pytest.mark.parametrize("cand", [
    None, [], {}, {"comparison": None, "provenance": _prov()},                       # fail payload / no analysis
    {"comparison": {"overall_similarity": 1}},                                          # older code: no provenance
    {"comparison": {"overall_similarity": 1}, "provenance": {"code": "c1"}},            # incomplete provenance
])
def test_unusable_candidates_refuse(cand):
    assert R.mismatch(cand, _prov()) is not None


def test_failed_chance_control_refuses_only_when_a_control_is_wanted():
    bad = _cand()
    bad["comparison"]["chance"] = {"path": "x", "error": "ValueError: boom"}
    assert R.mismatch(bad, _prov()) == "the chance control was not scored in those results"
    nochance = _cand(_prov(control_sha=None))
    nochance["comparison"].pop("chance")
    assert R.mismatch(nochance, _prov(control_sha=None)) is None


def test_try_reuse_drops_the_old_editability_stamp_and_does_not_mutate_the_file(tmp_path):
    f = tmp_path / "c.json"
    cand = _cand(editability="pass", generation_mode="x", editable_voice_count=3)
    f.write_text(json.dumps(cand))
    res, _ = R.try_reuse(f, _prov())
    assert res is not None and "editability" not in res and "editable_voice_count" not in res
    assert json.loads(f.read_text()) == cand
    assert R.try_reuse(tmp_path / "missing.json", _prov())[0] is None


def test_build_provenance_follows_file_bytes(files):
    a = R.build(str(files["orig"]), str(files["rend"]), 2, str(files["ctrl"]))
    assert a == R.build(str(files["orig"]), str(files["rend"]), 2.0, str(files["ctrl"]))
    _wav(files["rend"], 116, 2)
    assert R.build(str(files["orig"]), str(files["rend"]), 2, str(files["ctrl"]))["rendered_sha"] != a["rendered_sha"]


# ------------------------------------------------------------------ CLI
def test_cli_every_compare_carries_provenance(files):
    first = _first(files, "--control", str(files["ctrl"]))
    assert set(R.IDENTITY_KEYS) <= set(first["provenance"])
    assert "reused_from" not in first["provenance"]


def test_cli_identical_inputs_reuse_the_analysis_and_stamp_editability_fresh(files):
    first = _first(files, "--control", str(files["ctrl"]))
    cmp_json = files["dir"] / "best.cmp.json"
    planted = json.loads(cmp_json.read_text())
    planted["comparison"]["marker"] = "from-stage-7"
    planted["editability"] = "STALE"
    cmp_json.write_text(json.dumps(planted))
    out = files["dir"] / "comparison.json"
    p = _cli(str(files["orig"]), str(files["rend"]), "-d", "2.0", "-j", "--strudel", str(PASS_FIXTURE),
             "-o", str(out), "--reuse-from", str(cmp_json), "--control", str(files["ctrl"]))
    assert p.returncode == 0, p.stderr[-2000:]
    assert "compare: REUSED" in p.stderr
    res = json.loads(out.read_text())
    assert res["comparison"]["marker"] == "from-stage-7"                      # not recomputed
    assert res["comparison"]["overall_similarity"] == first["comparison"]["overall_similarity"]
    assert res["editability"] == "pass"                                          # fresh, not the planted STALE
    assert res["provenance"]["reused_from"] == str(cmp_json)
    assert {k: res["provenance"][k] for k in R.IDENTITY_KEYS} == {k: first["provenance"][k] for k in R.IDENTITY_KEYS}


@pytest.mark.parametrize("change", ["rendered_bytes", "original_bytes", "window", "control_added", "control_swapped"])
def test_cli_any_changed_input_recomputes(files, change):
    ctrl_args = [] if change == "control_added" else ["--control", str(files["ctrl"])]
    _first(files, *ctrl_args)
    cmp_json = files["dir"] / "best.cmp.json"
    planted = json.loads(cmp_json.read_text())
    planted["comparison"]["marker"] = "from-stage-7"
    cmp_json.write_text(json.dumps(planted))
    window, args = "2", list(ctrl_args)
    if change == "rendered_bytes":
        _wav(files["rend"], 118, 9)
    elif change == "original_bytes":
        _wav(files["orig"], 111, 8)
    elif change == "window":
        window = "1.5"
    elif change == "control_added":
        args = ["--control", str(files["ctrl"])]
    elif change == "control_swapped":
        args = ["--control", str(_wav(files["dir"] / "other.wav", 170, 4))]
    p = _cli(str(files["orig"]), str(files["rend"]), "-d", window, "-j", "--reuse-from", str(cmp_json), *args)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "compare: not reusing" in p.stderr and "REUSED" not in p.stderr
    res = json.loads(p.stdout)
    assert "marker" not in res["comparison"]
    assert "reused_from" not in res["provenance"]


def test_cli_a_reuse_file_without_provenance_is_recomputed(files):
    first = _first(files)
    first.pop("provenance")
    (files["dir"] / "best.cmp.json").write_text(json.dumps(first))
    p = _cli(str(files["orig"]), str(files["rend"]), "-d", "2", "-j", "--reuse-from", str(files["dir"] / "best.cmp.json"))
    assert p.returncode == 0 and "no provenance" in p.stderr and "provenance" in json.loads(p.stdout)


def test_cli_a_replay_is_refused_even_with_a_reusable_analysis(files):
    _first(files)
    out = files["dir"] / "comparison.json"
    p = _cli(str(files["orig"]), str(files["rend"]), "-d", "2", "-j", "--strudel", str(FAIL_FIXTURE),
             "-o", str(out), "--reuse-from", str(files["dir"] / "best.cmp.json"))
    assert p.returncode == 3
    res = json.loads(out.read_text())
    assert res["editability"] == "fail" and res["comparison"] is None
    assert "REUSED" not in p.stderr
