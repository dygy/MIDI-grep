# @layer: integration
# @spec: 003-editable-strudel-generation
# @regression
"""The bass plays the pitch the stem holds, not the equal-tempered note beside it (fix bass-flat-of-its-song).

Measured on VEM CÁ: the 808 riff sounds 0.6-1 semitone above the written notes (f0 33.6 under a written a1), so the
render's bass was flat of its own song: mix chroma_corr 0.699, and 0.814 with each note detuned to the stem.

Run: scripts/python/.venv/bin/python -m pytest scripts/python/tests/test_bass_tune.py -q
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("librosa")
pretty_midi = pytest.importorskip("pretty_midi")
sf = pytest.importorskip("soundfile")

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import bass_register as BR  # noqa: E402
import bass_shape as BS  # noqa: E402

SR = 22050
BPM = 120.0
BAR = 240.0 / BPM
NBARS = 4
SOUNDS = 33.4            # what the stem plays
WRITTEN = 33             # what the transcription wrote


def _hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _track(tmp_path: Path) -> Path:
    t = np.arange(int(NBARS * BAR * SR)) / SR
    gate = ((t % (BAR / 2)) < BAR / 2 - 0.05).astype(np.float32)
    bass = (0.6 * np.sin(2 * np.pi * _hz(SOUNDS) * t) * gate).astype(np.float32)
    sf.write(tmp_path / "bass.wav", bass, SR)
    sf.write(tmp_path / "melodic.wav", (0.2 * np.sin(2 * np.pi * _hz(69) * t) * gate).astype(np.float32), SR)
    sf.write(tmp_path / "drums.wav", np.zeros_like(bass), SR)
    for name, pitch in (("bass", WRITTEN), ("melodic", 69)):
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(0)
        for i in range(NBARS * 2):
            inst.notes.append(pretty_midi.Note(90, pitch, i * BAR / 2, (i + 1) * BAR / 2 - 0.05))
        pm.instruments.append(inst)
        pm.write(str(tmp_path / f"{name}.mid"))
    BR.measure(tmp_path / "bass.wav", tmp_path / ".pipeline" / "bass_f0.json")
    return tmp_path


def _generate(track: Path, mode: str, *extra: str) -> str:
    out = track / f"{mode}.strudel"
    cmd = [sys.executable, str(SCRIPTS / "generate_dynamic_strudel.py"), "--stems-dir", str(track), "--pack-dir",
           str(track), "--bass-midi", str(track / "bass.mid"), "--lead-midi", str(track / "melodic.mid"),
           "--base-url", "http://localhost:5555/x/", "--mode", mode, "--bpm", str(BPM), "--genre", "brazilian_funk",
           "--num-bars", str(NBARS), *extra, "--out", str(out)]
    if mode == "sample-instrument":
        cmd += ["--samples-url", "http://localhost:5555/x/samples.json", "--bass-sound", "x_bass",
                "--lead-sound", "x_lead"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return out.read_text()


def _values(code: str, name: str) -> list[float]:
    body = code.split(f"let {name} = [")[1].split("\n]")[0]
    return [float(t.split("@")[0]) for bar in re.findall(r'"([^"]*)"', body) for t in bar.split() if t != "~"]


def test_each_bass_note_is_detuned_to_the_stem_in_both_voices(tmp_path: Path) -> None:
    code = _generate(_track(tmp_path), "sample-instrument")
    tune = _values(code, "bassTune")
    assert len(tune) >= NBARS
    assert np.median(tune) == pytest.approx(SOUNDS - WRITTEN, abs=0.15)
    assert ".speed(semitones(bassTune))" in code          # the sample: playback rate, the same sample is picked
    assert "note(cat(...bass)).add(note(cat(...bassTune)))" in code     # the sine layer: pitch


def test_synth_sines_are_detuned_and_off_writes_the_grid(tmp_path: Path) -> None:
    track = _track(tmp_path)
    assert "note(cat(...bass)).add(note(cat(...bassTune)))" in _generate(track, "synth")
    assert "bassTune" not in _generate(track, "synth", "--bass-tune", "off")


def test_a_stem_that_holds_another_pitch_leaves_the_note_as_written() -> None:
    hop = 0.01
    reg = BR.Register({"hop_s": hop, "midi": [36.0] * 100 + [45.7] * 100, "rms": [0.1] * 200})
    notes = [BS.Note(0, 33, 8), BS.Note(8, 33, 8)]         # 3 st off; then 12.7 st off = an octave and 0.7
    assert BS.tune_notes(notes, reg, 0.125, BR.PITCH_CLASS_TOL_ST) == 1
    assert [n.tune for n in notes] == [0.0, 0.7]
