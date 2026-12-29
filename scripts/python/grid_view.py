#!/usr/bin/env python3
"""The generator's inputs on the SONG's beat grid.

Every voice is written on a 16th grid that starts at t = 0. A song whose first beat does not fall there sits
between two slots (SOLTEIRA: 54 ms of a 115 ms step on drums, bass and melodic alike), so each note rounds to
either neighbour at random. The drum slots already carried the measured phase (``generate_hybrid_strudel``,
``.late()``); bass, lead and chords did not, so the two groups also sounded half a step apart.

This writes a temporary view of the stems, the transcriptions and the bass f0 track with the first ``offset_s``
seconds removed: in the view the grid starts at 0, the generator's measurements run on it unchanged, and every
voice is played ``.late()`` by the same amount. ``offset_s`` is the phase of the detected drum hits (one value
for the whole piece). Nothing in the track directory is touched.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

import bass_register as BR

STEMS = ("bass", "drums", "melodic", "instrumental")


@dataclass(frozen=True)
class View:
    stems_dir: Path
    bass_midi: Path | None
    lead_midi: Path | None
    bass_f0: Path | None


def shift_audio(src: Path, dst: Path, offset_s: float) -> None:
    """``src`` from ``offset_s`` on, padded with silence to its own length."""
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    n = min(len(x), int(round(offset_s * sr)))
    sf.write(str(dst), np.concatenate([x[n:], np.zeros((n, x.shape[1]), dtype=x.dtype)]), sr, subtype="FLOAT")


def shift_midi(src: Path, dst: Path, offset_s: float) -> None:
    """Every note ``offset_s`` earlier. A note starting before the grid does takes its first step (as a drum hit
    there does, ``slot_of``); a note that ends before it is dropped."""
    out = pretty_midi.PrettyMIDI()
    for inst in pretty_midi.PrettyMIDI(str(src)).instruments:
        kept = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        kept.notes = [pretty_midi.Note(n.velocity, n.pitch, max(0.0, n.start - offset_s), n.end - offset_s)
                      for n in inst.notes if n.end - offset_s > 0]
        out.instruments.append(kept)
    out.write(str(dst))


def shift_f0(src: Path, dst: Path, offset_s: float, bass_wav: Path) -> None:
    """The f0 track without its first ``offset_s``, keyed to the shifted ``bass_wav``."""
    d = json.loads(src.read_text())
    n = min(len(d["midi"]), int(round(offset_s / d["hop_s"])))
    d["midi"] = d["midi"][n:] + [None] * n
    d["rms"] = d["rms"][n:] + [0.0] * n
    d["key"] = {**d["key"], "sha1": BR.stem_hash(bass_wav)}
    dst.write_text(json.dumps(d))


def build(out: Path, offset_s: float, stems_dir: Path, bass_midi: Path | None, lead_midi: Path | None,
          bass_f0: Path) -> View:
    """The view in ``out``. A missing input stays missing; a stale f0 track stays stale (the generator says so)."""
    for name in STEMS:
        src = stems_dir / f"{name}.wav"
        if src.exists():
            shift_audio(src, out / f"{name}.wav", offset_s)

    def midi(src: Path | None, name: str) -> Path | None:
        if src is None or not src.exists():
            return src
        shift_midi(src, out / name, offset_s)
        return out / name

    f0 = bass_f0
    if bass_f0.exists() and (stems_dir / "bass.wav").exists():
        try:
            if json.loads(bass_f0.read_text())["key"]["sha1"] == BR.stem_hash(stems_dir / "bass.wav"):
                f0 = out / "bass_f0.json"
                shift_f0(bass_f0, f0, offset_s, out / "bass.wav")
        except (OSError, ValueError, KeyError):
            f0 = bass_f0
    return View(out, midi(bass_midi, "bass.mid"), midi(lead_midi, "lead.mid"), f0)
