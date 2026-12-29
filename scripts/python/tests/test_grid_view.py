"""The generator's view of the inputs on the song's beat grid (grid_view.py)."""
import json

import numpy as np
import pretty_midi
import soundfile as sf

import bass_register as BR
import bass_shape as BS
import grid_view as GV

SR = 22050
OFFSET = 0.06


def _click(path, at_s, total_s=1.0):
    x = np.zeros(int(total_s * SR), dtype=np.float32)
    x[int(at_s * SR)] = 1.0
    sf.write(str(path), x, SR, subtype="FLOAT")


def _midi(path, starts):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes = [pretty_midi.Note(90, 40, s, s + 0.1) for s in starts]
    pm.instruments.append(inst)
    pm.write(str(path))


def test_view_moves_audio_midi_and_f0_onto_the_grid(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    for name in ("bass", "drums", "melodic"):
        _click(src / f"{name}.wav", 0.5 + OFFSET)
    _midi(src / "bass.mid", [0.01, 0.5 + OFFSET])
    f0 = src / "f0.json"
    f0.write_text(json.dumps({"key": {"sha1": BR.stem_hash(src / "bass.wav")}, "hop_s": OFFSET / 2,
                              "midi": [1.0, 2.0, 3.0, 4.0], "rms": [0.1, 0.2, 0.3, 0.4]}))

    view = GV.build(out, OFFSET, src, src / "bass.mid", src / "missing.mid", f0)

    x, sr = sf.read(str(view.stems_dir / "bass.wav"))
    assert len(x) == SR and abs(int(np.argmax(x)) / sr - 0.5) < 1e-3
    starts = [n.start for n in pretty_midi.PrettyMIDI(str(view.bass_midi)).instruments[0].notes]
    assert np.allclose(starts, [0.0, 0.5], atol=2e-3)
    assert view.lead_midi == src / "missing.mid"
    d = json.loads(view.bass_f0.read_text())
    assert d["midi"] == [3.0, 4.0, None, None] and d["rms"] == [0.3, 0.4, 0.0, 0.0]
    assert d["key"]["sha1"] == BR.stem_hash(view.stems_dir / "bass.wav")
    assert not (out / "instrumental.wav").exists()


def test_stale_f0_stays_stale(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    _click(src / "bass.wav", 0.5)
    f0 = src / "f0.json"
    f0.write_text(json.dumps({"key": {"sha1": "other"}, "hop_s": 0.01, "midi": [1.0], "rms": [0.1]}))
    assert GV.build(out, OFFSET, src, None, None, f0).bass_f0 == f0


def test_shifted_evidence_keeps_the_attacks_of_the_whole_stem():
    t = np.arange(int(3.0 * SR)) / SR
    y = np.zeros_like(t, dtype=np.float32)
    for at in (0.07, 1.07, 2.07):
        sel = (t >= at) & (t < at + 0.3)
        y[sel] = np.sin(2 * np.pi * 220 * t[sel]).astype(np.float32)
    whole, shifted = BS.StemEvidence(y), BS.StemEvidence(y).shift(OFFSET)
    assert len(shifted.onsets) == len(whole.onsets)
    assert np.allclose(shifted.onsets, np.maximum(whole.onsets - OFFSET, 0.0))
    assert len(shifted.peak_attacks) == len(whole.peak_attacks)
    assert len(shifted.rms) == len(whole.rms) - int(round(OFFSET / whole.hop_s))
