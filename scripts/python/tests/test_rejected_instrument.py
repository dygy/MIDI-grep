# @layer: integration
# @regression
"""A part whose instrument stage 5 rejected (no sample survived pitch verification) has no voice in the piece."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parent.parent
SR, BPM, BARS = 44100, 120, 4


def _track(root: Path) -> Path:
    t = np.arange(SR * BARS * 2) / SR
    env = (np.mod(t, 0.5) < 0.3).astype(float)
    for name, hz in (("bass", 65.41), ("drums", 100.0), ("melodic", 440.0)):
        sf.write(root / f"{name}.wav", (0.3 * env * np.sin(2 * np.pi * hz * t)).astype(np.float32), SR)
    for name, pitch in (("bass", 36), ("melodic", 69)):
        pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)
        inst = pretty_midi.Instrument(0)
        inst.notes = [pretty_midi.Note(90, pitch, i * 0.5, i * 0.5 + 0.3) for i in range(BARS * 4)]
        pm.instruments.append(inst)
        pm.write(str(root / f"{name}.mid"))
    (root / "instruments").mkdir()
    return root


@pytest.mark.parametrize("mode", ["sample-instrument", "synth"])
def test_the_rejected_part_has_no_voice(tmp_path: Path, mode: str) -> None:
    stems = _track(tmp_path)

    def generate(rejected: list[str]) -> str:
        (stems / "instruments" / "verification.json").write_text(json.dumps({"rejected": rejected}))
        out = stems / "out.strudel"
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "generate_dynamic_strudel.py"), "--mode", mode,
             "--stems-dir", str(stems), "--pack-dir", str(stems), "--base-url", "http://localhost:5555/x",
             "--samples-url", "http://localhost:5555/x/instruments/samples.json",
             "--bass-sound", "x_bass", "--lead-sound", "x_lead",
             "--bass-midi", str(stems / "bass.mid"), "--lead-midi", str(stems / "melodic.mid"),
             "--bpm", str(BPM), "--key", "C major", "--genre", "brazilian_funk", "--num-bars", str(BARS),
             "--out", str(out)], capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr[-2000:]
        return out.read_text()

    full, without = generate([]), generate(["x_bass"])
    assert full != without
    if mode == "sample-instrument":
        assert 'x_bass' in full and 'x_bass' not in without and 'x_lead' in without
