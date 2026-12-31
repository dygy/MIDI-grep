# @layer: integration
# @regression
"""Synth-mode lead timbre measured from the melodic stem (synth_timbre.py): the preset ``gm_lead_2_sawtooth`` sounded
like a different song; the lead now plays the harmonics of the written notes as the stem sounds them."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import polyphony  # noqa: E402
import synth_timbre as ST  # noqa: E402

GEN = SCRIPTS / "generate_dynamic_strudel.py"
SR, BPM, BARS = 44100, 120.0, 4
PITCHES = [74, 79, 76, 81]                       # one per beat
PROFILE = {1: 1.0, 3: 0.4, 5: 0.15}              # harmonic -> amplitude


def _stem(noise: float = 0.0) -> np.ndarray:
    beat = 60.0 / BPM
    t = np.arange(int(SR * beat)) / SR
    rng = np.random.default_rng(1)
    notes = []
    for i in range(BARS * 4):
        f0 = 440 * 2 ** ((PITCHES[i % 4] - 69) / 12)
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.005)
        notes.append(0.2 * fade * sum(a * np.sin(2 * np.pi * k * f0 * t) for k, a in PROFILE.items()))
    y = np.concatenate(notes)
    return (y + noise * rng.standard_normal(len(y))).astype(np.float32)


def _bars() -> list[str]:
    return [" ".join(f"{ST.NOTE_NAMES[p % 12]}{p // 12 - 1}@4" for p in PITCHES)] * BARS


def test_upper_harmonics_keep_their_power_with_few_voices():
    saw = [1.0 / k for k in range(1, ST.MAX_PARTIALS + 1)]
    layers = ST.voices(saw)
    assert layers[0][0] == "sawtooth" and len(layers) == 1          # a saw stem needs no extra sine
    odd = [1.0, 0.0, 0.5] + [0.0 if k % 2 == 0 else 0.6 / k for k in range(4, 28)]
    got, want = ST.played_power(ST.voices(odd)), np.asarray(odd)
    assert np.sum(got[3:len(odd)] ** 2) / np.sum(got[:3] ** 2) == pytest.approx(np.sum(want[3:] ** 2) / np.sum(want[:3] ** 2), rel=0.15)


def test_note_windows_follow_weights_and_chords():
    w = ST.note_windows(["c4@2 ~ [e4,g4]"], 120.0, offset=0.5)
    assert w == [(0.5, 1.5, 60), (2.0, 2.5, 64), (2.0, 2.5, 67)]


def test_measured_harmonics_are_the_stems(tmp_path):
    sf.write(tmp_path / "m.wav", _stem(), SR)
    spec = ST.measure(tmp_path / "m.wav", [_bars()], BPM)
    got = ST.played_power(ST.voices(spec["partials"]))
    assert got[2] / got[0] == pytest.approx(0.4, abs=0.04)
    assert got[1] / got[0] < 0.03 and len(ST.voices(spec["partials"])) <= 1 + ST.SINES


def test_noise_share_follows_the_stem(tmp_path):
    for name, level in (("clean", 0.0), ("breathy", 0.03)):
        sf.write(tmp_path / f"{name}.wav", _stem(level), SR)
    clean = ST.measure(tmp_path / "clean.wav", [_bars()], BPM)
    breathy = ST.measure(tmp_path / "breathy.wav", [_bars()], BPM)
    assert ST.noise_control(clean) < 0.02 < ST.noise_control(breathy)


def test_tone_layers_count_as_voices():
    spec = {"partials": [1.0, 0.0, 0.4], "noise_ratio": 0.0, "notes": 16}
    body = 'let lead = [\n  "d5 g5"\n]\n$: {}note(cat(...lead)){}.s("sine")\n'
    one = "const cps = 0.5\n" + body.format("", "")
    two = "const cps = 0.5\n" + "\n".join(ST.tone_js("lead", spec)) + "\n" + body.format("leadTone(", ")")
    assert polyphony.estimate(two)["events"] == len(ST.voices(spec["partials"])) * polyphony.estimate(one)["events"]


def _generate(tmp_path: Path, *extra: str) -> tuple[str, dict]:
    stems, pack = tmp_path / "stems", tmp_path / "pack"
    stems.mkdir(exist_ok=True), pack.mkdir(exist_ok=True)
    for n in ("melodic", "bass", "drums"):
        sf.write(stems / f"{n}.wav", _stem(), SR)
    pm, inst = pretty_midi.PrettyMIDI(), pretty_midi.Instrument(0)
    for i in range(BARS * 4):
        inst.notes.append(pretty_midi.Note(100, PITCHES[i % 4], i * 0.5, i * 0.5 + 0.48))
    pm.instruments.append(inst)
    pm.write(str(pack / "melodic.mid")), pm.write(str(pack / "bass.mid"))
    out = tmp_path / "out.strudel"
    proc = subprocess.run([sys.executable, str(GEN), "--stems-dir", str(stems), "--pack-dir", str(pack),
                           "--bass-midi", str(pack / "bass.mid"), "--lead-midi", str(pack / "melodic.mid"),
                           "--base-url", "http://localhost:5555/x", "--mode", "synth", "--bpm", str(BPM),
                           "--num-bars", str(BARS), "--out", str(out), *extra],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return out.read_text(), json.loads(proc.stdout[proc.stdout.index("{"):])


def test_synth_lead_plays_the_measured_harmonics_not_a_preset(tmp_path):
    code, summary = _generate(tmp_path)
    assert "gm_lead" not in code and ".partials(" not in code     # the owner's player has no custom waveform
    assert re.search(r"leadTone\(.*cat\(\.\.\.lead\)", code)
    assert re.search(r"const leadVoices = \[\['(sawtooth|square|triangle|sine)', 1, ", code)
    assert summary["lead_sound"] == "measured" and summary["lead_timbre"]["partials"]
    assert summary["editability"] == "pass"


def test_env_correction_does_not_switch_the_measured_lead_off(tmp_path):
    env = tmp_path / "env.json"
    env.write_text(json.dumps({"voices": {"master": [1.0] * BARS}, "bass_notes": {}}))
    code, _ = _generate(tmp_path, "--env-correction", str(env))
    assert "leadTone(" in code


def test_palette_timbre_keeps_the_preset(tmp_path):
    code, summary = _generate(tmp_path, "--lead-timbre", "palette")
    assert "leadTone" not in code and summary["lead_timbre"] is None and summary["lead_sound"] != "measured"


def test_measured_timbre_keeps_the_low_pass(tmp_path):
    """fx_automation's per-bar cutoff lives in the same chain as the preset name: swapping the sound must not drop it."""
    code, _ = _generate(tmp_path, "--fx-automation", "auto")
    assert re.search(r"leadTone\(.*cat\(\.\.\.lead\).*\.lpf\(", code) and '.s("gm_' not in code


def test_a_harmonic_the_carrier_already_plays_needs_no_sine_whatever_the_rounding(monkeypatch):
    """On one CPU the saw's own 2nd harmonic left 0.0 for one sign, on CI -1e-17: the other sign added a sine at 0.55."""
    saw = [1.0 / k for k in range(1, ST.MAX_PARTIALS + 1)]
    real = ST._series

    def nudged(name):
        s = real(name).copy()
        s[1] *= 1 - 1e-15          # the carrier's 2nd harmonic one rounding step quieter
        return s

    monkeypatch.setattr(ST, "_series", nudged)
    layers = ST.voices(saw)
    assert layers[0][0] == "sawtooth" and len(layers) == 1
