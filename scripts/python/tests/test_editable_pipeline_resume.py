# @layer: integration
# @spec: 004-second-reference-track
# @regression
"""editable-pipeline.sh resume logic, driven end-to-end against a hermetic copy of the repo whose heavy tools are
stubs (they log their argv): stage 3/4 follow the track's CURRENT bpm, stage 5/6 follow what was rebuilt, stage 7
reruns a best.params in the removed-CV format."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

soundfile = pytest.importorskip("soundfile")
SCRIPTS = Path(__file__).resolve().parent.parent
REPO = SCRIPTS.parent.parent
SLUG, TITLE = "trk", "Trk"

STUBS = {
    "detect_drums_bands.py": 'import sys, json\nfrom pathlib import Path\n'
        'a = sys.argv[1:]\nif "--version" in a: print(2); sys.exit(0)\nout = a[a.index("--out") + 1]\n'
        'open(Path(__file__).parent / "calls.log", "a").write("drums_bands bpm=" + a[a.index("--bpm") + 1] + "\\n")\n'
        'open(out, "w").write("{}")\n',
    "build_sample_pack.py": 'import sys, json\nfrom pathlib import Path\n'
        'a = sys.argv[1:]\nout = Path(a[a.index("--out") + 1])\nbase = a[a.index("--base-url") + 1]\n'
        'open(Path(__file__).parent / "calls.log", "a").write("sample_pack bpm=" + a[a.index("--bpm") + 1] + "\\n")\n'
        '(out / "drums").mkdir(parents=True, exist_ok=True)\n(out / "drums" / "bd.wav").write_bytes(b"x")\n'
        '(out / "pack.json").write_text("{}")\n(out / "strudel.json").write_text("{}")\n'
        '(out / "samples.json").write_text(json.dumps({"_base": base}))\n',
    "build_instruments.py": 'import sys, json\nfrom pathlib import Path\n'
        'a = sys.argv[1:]\nout = Path(a[a.index("--out") + 1])\nbase = a[a.index("--base-url") + 1]\n'
        'open(Path(__file__).parent / "calls.log", "a").write("instruments\\n")\n'
        'out.mkdir(parents=True, exist_ok=True)\n(out / "samples.json").write_text(json.dumps({"_base": base, "bass": ["bass.wav"]}))\n'
        '(out / "verification.json").write_text("{}")\n'
        'model = Path(a[a.index("--models") + 1])\n(out / "bass.wav").write_bytes((model / "a.wav").read_bytes())\n',
    "bass_register.py": 'import sys\na = sys.argv[1:]\nopen(a[a.index("--out") + 1], "w").write("{}")\n',   # stage 3b (real one needs a real stem)
    "stem_repair.py": 'import sys\na = sys.argv[1:]\nprint(a[a.index("--track") + 1])\n',   # stage 3c: nothing moved -> the track dir
    # the real planner (pack_sync, symlinked in) decides; only the network step is stubbed
    "upload_r2.py": 'import sys\nfrom pathlib import Path\nimport pack_sync\n'
        'a = sys.argv[1:]\npack = Path(a[a.index("--pack-dir") + 1])\n'
        'base = a[a.index("--public-base") + 1].rstrip("/") + "/" + a[a.index("--prefix") + 1].strip("/")\n'
        'h = pack_sync.hash_served(pack)\nplan = pack_sync.plan_sync(pack, base, a[a.index("--bucket") + 1], force="--full" in a, hashes=h)\n'
        'if "--check" in a:\n    sys.exit(0 if plan.is_noop else 3)\n'
        'open(Path(__file__).parent / "calls.log", "a").write("upload\\n")\n'
        'pack_sync.write_state(pack, base, a[a.index("--bucket") + 1], h)\n',
    "compare_audio.py": 'import sys\nsys.exit(9)\n',        # stops the pipeline right after stage 7 (stage 8 dies)
    "transcribe.py": 'import sys\nopen(sys.argv[2], "w").write("mid")\n',
    "cache_budget.py": "",   # the real preflight reads THIS machine's free disk and RAM (test_cache_budget.py covers it)
}


def _exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture()
def repo(tmp_path: Path):
    root = tmp_path / "repo"
    sp = root / "scripts" / "python"
    sp.mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "editable-pipeline.sh", root / "scripts" / "editable-pipeline.sh")
    for f in SCRIPTS.glob("*.py"):
        if f.name not in STUBS and f.name != "renderer.py":
            (sp / f.name).symlink_to(f)
    shutil.copy(SCRIPTS / "renderer.py", sp / "renderer.py")      # copied: NODE_DIST must resolve inside the hermetic tree
    for name, body in STUBS.items():
        (sp / name).write_text(body)
    _exe(sp / ".venv" / "bin" / "python", f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    _exe(root / "bin" / "midi-grep",                              # stage 5 trainer: logs, writes a note-grain model
         '#!/bin/bash\nwhile [ $# -gt 0 ]; do case "$1" in --name) n="$2"; shift 2;; --output) o="$2"; shift 2;; '
         '*) shift;; esac; done\necho "train $n" >> "$(dirname "$0")/../scripts/python/calls.log"\nmkdir -p "$o/$n"\n'
         'echo \'{"grain_mode": "notes"}\' > "$o/$n/metadata.json"\necho x > "$o/$n/a.wav"\n')
    _exe(root / "scripts" / "auto-calibrate.sh",
         '#!/bin/bash\necho "auto-calibrate $*" >> "$(dirname "$0")/python/calls.log"\nexit 7\n')
    (root / "scripts" / "node" / "dist").mkdir(parents=True)
    (root / "scripts" / "node" / "dist" / "render-strudel-offline.js").write_text("//")
    (root / "eval" / "datasets").mkdir(parents=True)
    (root / "eval" / "datasets" / "reference_tracks.yaml").write_text("tracks: []\n")
    (root / "eval" / "gate.py").write_text("")
    bindir = tmp_path / "bin"
    _exe(bindir / "curl", "#!/bin/bash\nexit 0\n")
    _exe(bindir / "node", "#!/bin/bash\necho /bin/sh\n")   # renderer.py browser: puppeteer's Chromium "is installed"
    track = root / ".cache" / "stems" / TITLE
    track.mkdir(parents=True)
    for n in ("original", "bass", "drums", "melodic", "vocals"):
        soundfile.write(str(track / f"{n}.wav"), (0.1 * np.ones((2205, 2))).astype("float32"), 44100, subtype="FLOAT")
    set_bpm(track, 129.989)
    pack = track / "sample_pack"
    pack.mkdir()
    (pack / "bass.mid").write_text("m")
    (pack / "melodic.mid").write_text("m")
    for role in ("bass", "lead"):
        m = root / "models" / f"{SLUG}_{role}"
        m.mkdir(parents=True)
        (m / "metadata.json").write_text(json.dumps({"grain_mode": "notes"}))
        (m / "a.wav").write_bytes(b"x")
    return type("Repo", (), {"root": root, "track": track, "pack": pack, "bin": bindir,
                             "calls": sp / "calls.log", "pw": track / ".pipeline"})


def set_bpm(track: Path, bpm: float) -> None:
    (track / "metadata.json").write_text(json.dumps(
        {"title": TITLE, "bpm": bpm, "bpm_method": "phase", "key": "C minor", "genre": "g", "duration": 100.0,
         "genre_text": {"status": "ok", "genre": "unknown"}}))   # stamped by the current code: stage 1b has nothing to redo


def run(repo, *args: str) -> subprocess.CompletedProcess:
    env = {"PATH": f"{repo.bin}:/usr/bin:/bin", "HOME": str(repo.root)}
    return subprocess.run(["/bin/bash", str(repo.root / "scripts" / "editable-pipeline.sh"), "--title", TITLE,
                           "--prefix", SLUG, *args], capture_output=True, text=True, env=env, timeout=120)


def calls(repo) -> list[str]:
    return repo.calls.read_text().splitlines() if repo.calls.exists() else []


# --- #4 stages 3/4 follow the track's current bpm ------------------------------------------------------
def test_stages_3_and_4_are_rebuilt_when_the_stamped_bpm_changes(repo):
    run(repo, "--local", "--mode", "synth")
    assert "drums_bands bpm=129.989" in calls(repo) and "sample_pack bpm=129.989" in calls(repo)
    n = len(calls(repo))
    r = run(repo, "--local", "--mode", "synth")
    assert [c for c in calls(repo)[n:] if c.startswith(("drums_bands", "sample_pack"))] == [], r.stderr   # unchanged bpm: reuse
    set_bpm(repo.track, 130.0)                                    # the forced re-stamp moved the bpm
    n = len(calls(repo))
    r = run(repo, "--local", "--mode", "synth")
    again = calls(repo)[n:]
    assert "drums_bands bpm=130.0" in again and "sample_pack bpm=130.0" in again, r.stderr


def test_a_title_that_names_no_cache_dir_finds_the_track_by_the_urls_video_id(repo):
    # 2026-10-28: --title "Automotivo XM, Taka Taka Taka Ta" vs the cache dir the extractor named after the YouTube title
    # ("Automotivo XM, Taka Taka Taka Tá (Dj Brunin XM"): the title lookup exited empty and stage 1 died with
    # "produced no complete track dir" although the stems were there, findable by video id
    meta = json.loads((repo.track / "metadata.json").read_text())
    (repo.track / "metadata.json").write_text(json.dumps({**meta, "video_id": "VID123abc"}))
    env = {"PATH": f"{repo.bin}:/usr/bin:/bin", "HOME": str(repo.root)}
    r = subprocess.run(["/bin/bash", str(repo.root / "scripts" / "editable-pipeline.sh"), "--title", "Trk, other spelling",
                        "--url", "https://youtu.be/VID123abc", "--prefix", SLUG, "--local", "--mode", "synth"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert f"stage 1 skip: stems + metadata exist in {repo.track}" in r.stderr, r.stderr[-1500:]


# --- #3 stage 6 follows what was rebuilt ---------------------------------------------------------------
def test_upload_is_repeated_when_the_pack_changed_after_the_last_upload(repo):
    run(repo, "--r2", "--mode", "synth")
    assert calls(repo).count("upload") == 1
    n = len(calls(repo))
    run(repo, "--r2", "--mode", "synth")
    assert calls(repo)[n:].count("upload") == 0, "nothing changed: the upload must be skipped"
    (repo.pack / "drums_bands.json").write_text('{"stage": 3}')    # an analysis file: never served, never re-uploaded
    r = run(repo, "--r2", "--mode", "synth")
    assert calls(repo)[n:].count("upload") == 0, "drums_bands.json is not served: the upload must be skipped"
    model_file = repo.root / "models" / f"{SLUG}_bass" / "a.wav"   # stage 5 retrained the bass model
    model_file.write_bytes(b"retrained")
    n = len(calls(repo))
    r = run(repo, "--r2", "--mode", "synth")
    again = calls(repo)[n:]
    assert "instruments" in again, r.stderr                        # the manifest follows its models
    assert again.count("upload") == 1, "R2 would keep serving the stale instruments"


# --- #5 old-format best.params ------------------------------------------------------------------------
OLD = "0.4 0.7 1.0 5000 0.1 0.6 1.0 422 300"
NEW = "0.4 0.7 1.0 5000 0.1 0.6 422 300"


def _code_version(repo, stage: str = "calibrate") -> str:
    # hashed in the hermetic copy: its stubbed pack builder is part of what a calibrated render depends on
    return subprocess.run([sys.executable, str(repo.root / "scripts" / "python" / "calibration_memory.py"),
                           "code-version", "--stage", stage], capture_output=True, text=True, check=True).stdout.strip()


def _inputs_key(repo) -> str:
    """What the pipeline's stage 7 will compute (pipeline_helpers.py inputs-key) for the repo's current inputs."""
    bpm = json.loads((repo.track / "metadata.json").read_text())["bpm"]
    pack = repo.track / "sample_pack"
    return subprocess.run([sys.executable, str(repo.root / "scripts" / "python" / "pipeline_helpers.py"), "inputs-key",
                           str(bpm), str(pack / "drums_bands.json"), str(pack / "instruments" / "samples.json"),
                           str(repo.track / "repair.json"), str(pack / "bass.mid")],   # no stage-3c view: the track's bass notes
                          capture_output=True, text=True, check=True).stdout.strip()


def _seed_best(repo, mode: str, params: str, code: str | None = None, inputs: str | None = None) -> Path:
    w = repo.pw / mode
    w.mkdir(parents=True, exist_ok=True)
    for n, body in (("best.strudel", "//"), ("best.wav", "w"), ("best.cmp.json", "{}"), ("best.params", params + "\n"),
                    ("result.json", "{}"), ("best.code", (code if code is not None else _code_version(repo)) + "\n"),
                    ("best.inputs", (inputs if inputs is not None else _inputs_key(repo)) + "\n")):
        (w / n).write_text(body)
    return w


def test_old_format_best_params_reruns_the_stage_and_invalidates_its_result(repo):
    w = _seed_best(repo, "sample-instrument", OLD)
    r = run(repo, "--local", "--mode", "sample-instrument")
    assert any(c.startswith("auto-calibrate") for c in calls(repo)), r.stderr
    assert "old (CV) format" in r.stderr and not (w / "result.json").exists()


def test_current_format_best_params_is_reused(repo):
    run(repo, "--local", "--mode", "sample-instrument")           # builds the inputs a calibration is made from
    _seed_best(repo, "sample-instrument", NEW)                     # a current best made from exactly those inputs
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "sample-instrument")
    assert not any(c.startswith("auto-calibrate") for c in calls(repo)), r.stderr
    assert "stage 7 skip (sample-instrument)" in r.stderr


def test_synth_does_not_start_from_an_old_format_sample_instrument_params(repo):
    _seed_best(repo, "sample-instrument", OLD)
    run(repo, "--local", "--mode", "synth")
    ac = [c for c in calls(repo) if c.startswith("auto-calibrate")]
    assert ac and "--seed" not in ac[0], ac            # auto-calibrate --seed would exit 64 on the 9-field line
    _seed_best(repo, "sample-instrument", NEW)
    (repo.calls).write_text("")
    run(repo, "--local", "--mode", "synth")
    assert f"--seed {NEW}" in [c for c in calls(repo) if c.startswith("auto-calibrate")][0]


def test_synth_is_seeded_with_the_sample_magnitudes_but_not_its_sub_octave(repo):
    """The 9th knob (sub-sine octave up) is a per-instrument decision: synth must re-trial it, not inherit su=1."""
    run(repo, "--local", "--mode", "sample-instrument")               # builds the inputs a calibration is made from
    _seed_best(repo, "sample-instrument", NEW + " 1")                 # BM..MG BL LH SU=1 (9 fields)
    (repo.calls).write_text("")
    run(repo, "--local", "--mode", "synth")
    ac = [c for c in calls(repo) if c.startswith("auto-calibrate")][0]
    assert f"--seed {NEW}" in ac and f"--seed {NEW} 1" not in ac, ac


def test_synth_is_not_seeded_from_a_sample_best_at_another_bpm(repo):
    """2026-11-18: a sample-instrument best calibrated at the old tempo seeded the synth search after the tempo changed."""
    run(repo, "--local", "--mode", "sample-instrument")
    _seed_best(repo, "sample-instrument", NEW, inputs="112.516|0000000000000000")
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "synth")
    ac = [c for c in calls(repo) if c.startswith("auto-calibrate")][0]
    assert "--seed" not in ac and "no current sample-instrument calibration" in r.stderr, ac


def test_best_from_other_inputs_reruns_the_stage(repo):
    """2026-11-08: a new bpm / drum detector / instruments manifest never reached a calibrated piece."""
    run(repo, "--local", "--mode", "sample-instrument")
    w = _seed_best(repo, "sample-instrument", NEW, inputs="129.989|0000000000000000")
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "sample-instrument")
    assert any(c.startswith("auto-calibrate") for c in calls(repo)), r.stderr
    assert "made from other inputs" in r.stderr and not (w / "result.json").exists()


def test_a_moved_808_gives_the_bass_its_notes_and_grains_from_the_view(repo):
    """BibiBabydoll (2026-11-08): stage 3c moved the 808 into the view, but the bass notes (stage 2) and the bass
    instrument (stage 5) still came from the track's bass.wav - vocal bleed. Both now come from the view."""
    run(repo, "--local", "--mode", "sample-instrument")     # no view yet: both models record what they were cut from
    (repo.calls).write_text("")
    view = repo.pw / "stems"
    view.mkdir(parents=True)
    shutil.copy(repo.track / "bass.wav", view / "bass.wav")
    sp = repo.root / "scripts" / "python"
    (sp / "stem_repair.py").write_text(f'print({str(view)!r})\n')
    (sp / "transcribe.py").write_text('import sys\nfrom pathlib import Path\nopen(sys.argv[2], "w").write("mid")\n'
                                      'open(Path(__file__).parent / "calls.log", "a").write("transcribe " + sys.argv[1] + "\\n")\n')
    r = run(repo, "--local", "--mode", "sample-instrument")
    log = calls(repo)
    assert f"transcribe {view / 'bass.wav'}" in log, r.stderr
    assert (view / "bass.mid").is_file()
    assert "train trk_bass" in log and "train trk_lead" not in log    # the bass model's source changed; the lead's did not
    assert f"from {view}/bass.wav" in r.stderr
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "sample-instrument")             # nothing changed: neither is redone
    assert not any(c.startswith(("transcribe", "train")) for c in calls(repo)), r.stderr


# --- a best render calibrated by other code is rerun (a code change must reach the output) ----------------
@pytest.mark.parametrize("stamp", ["0000000000", ""])
def test_best_from_other_code_reruns_the_stage_and_invalidates_its_result(repo, stamp):
    w = _seed_best(repo, "synth", NEW, code=stamp)
    if not stamp:
        (w / "best.code").unlink()                    # a best written before renders were stamped
    r = run(repo, "--local", "--mode", "synth")
    assert any(c.startswith("auto-calibrate") for c in calls(repo)), r.stderr
    assert "from other code" in r.stderr and not (w / "result.json").exists()


# --- a sample pack cut by other builder code is rebuilt (a one-shot fix must reach the pack) ---------------
def test_pack_from_other_builder_code_is_rebuilt_and_its_calibration_rerun(repo):
    run(repo, "--local", "--mode", "synth")
    assert (repo.pw / "pack.code").read_text().strip() == _code_version(repo, "pack")
    _seed_best(repo, "synth", NEW)
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "synth")
    assert not [c for c in calls(repo) if c.startswith(("sample_pack", "auto-calibrate"))], r.stderr   # same code: reuse
    builder = repo.root / "scripts" / "python" / "build_sample_pack.py"
    builder.write_text(builder.read_text() + "# one-shot cut changed\n")
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "synth")
    assert any(c.startswith("sample_pack") for c in calls(repo)), r.stderr
    assert any(c.startswith("auto-calibrate") for c in calls(repo)), "a best render on the old pack was kept"


# --- a missing renderer browser stops the run before calibration, with the install command ---------------
def test_missing_renderer_browser_stops_before_calibration(repo):
    _exe(repo.bin / "node", "#!/bin/bash\necho /nonexistent/chrome\n")   # a cleared ~/.cache/puppeteer
    r = run(repo, "--local", "--mode", "synth")
    assert r.returncode != 0 and "puppeteer browsers install" in r.stderr, r.stderr
    assert not any(c.startswith("auto-calibrate") for c in calls(repo))


# --- an instrument model cut by other grain code is retrained (a grain fix must reach the instruments) -----
def test_instrument_model_from_other_grain_code_is_retrained(repo):
    run(repo, "--local", "--mode", "synth")
    stamp = repo.root / "models" / f"{SLUG}_bass" / ".code"
    assert stamp.read_text().strip() == _code_version(repo, "instruments")
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "synth")
    assert not [c for c in calls(repo) if c.startswith("train")], r.stderr          # same code: reuse
    grains = repo.root / "scripts" / "python" / "pitched_grains.py"
    grains.unlink()                                               # the symlinked real module -> a changed copy
    grains.write_text("# grain cut changed\n")
    (repo.calls).write_text("")
    r = run(repo, "--local", "--mode", "synth")
    assert f"train {SLUG}_bass" in calls(repo) and f"train {SLUG}_lead" in calls(repo), r.stderr
    assert any(c.startswith("auto-calibrate") for c in calls(repo)), "a best render on the old instruments was kept"


# --- a stem with no transcribed notes has no part: no instrument, no crash (Tatuagem No Pescoco 2026-11-07) -------
def test_a_bass_stem_without_notes_gets_no_instrument_and_does_not_stop_the_run(repo):
    import pretty_midi
    pretty_midi.PrettyMIDI().write(str(repo.pack / "bass.mid"))        # Basic Pitch found nothing: a valid, empty MIDI
    shutil.rmtree(repo.root / "models" / f"{SLUG}_bass")
    r = run(repo, "--local", "--mode", "synth")
    assert f"train {SLUG}_bass" not in calls(repo), r.stderr
    assert f"train {SLUG}_lead" in calls(repo) and "instruments" in calls(repo), r.stderr
    assert "no bass part (bass.mid has no notes)" in r.stderr
    assert any(c.startswith("auto-calibrate") for c in calls(repo)), r.stderr   # the run reached stage 7


# --- 2026-12-29: complete stems but no analysis anywhere ----------------------------------------------------------
def test_stems_without_an_analysed_bpm_rerun_stage_1_from_the_recorded_url(repo):
    # An extraction killed after Demucs (the Mac ran out of RAM) left all stems and a metadata.json with only
    # title/url: stage 1 skipped, stage 1b found no bpm in the track metadata nor in any vNNN and the stamp died.
    (repo.track / "metadata.json").write_text(json.dumps({"title": TITLE, "url": "https://youtu.be/VID123abc"}))
    r = run(repo, "--local", "--mode", "synth")
    assert "stage 1: extract stems + analysis" in r.stderr, r.stderr[-1500:]
    assert "stage 1 skip" not in r.stderr



# --- MIDIGREP_HOSTING: the default hosting on a machine without the Cloudflare token (the second Mac's autopilot) --------
def _run_env(repo, extra_env: dict, *args: str) -> subprocess.CompletedProcess:
    env = {"PATH": f"{repo.bin}:/usr/bin:/bin", "HOME": str(repo.root), **extra_env}
    return subprocess.run(["/bin/bash", str(repo.root / "scripts" / "editable-pipeline.sh"), "--title", TITLE,
                           "--prefix", SLUG, *args], capture_output=True, text=True, env=env, timeout=120)


def test_midigrep_hosting_local_is_the_default_without_a_flag(repo):
    r = _run_env(repo, {"MIDIGREP_HOSTING": "local"}, "--mode", "synth")
    assert "host=local" in r.stderr and "upload" not in calls(repo), r.stderr[-1500:]


def test_an_explicit_flag_beats_midigrep_hosting(repo):
    _run_env(repo, {"MIDIGREP_HOSTING": "local"}, "--r2", "--mode", "synth")
    assert calls(repo).count("upload") == 1


def test_a_bad_midigrep_hosting_is_refused(repo):
    r = _run_env(repo, {"MIDIGREP_HOSTING": "s3"}, "--mode", "synth")
    assert r.returncode != 0 and "hosting must be r2 or local" in r.stderr
