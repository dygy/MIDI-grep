#!/usr/bin/env python3
"""bass_dynamics.py - the level each written BASS note must play at, measured closed-loop on the bass voice rendered alone.

Why: every written bass note plays at the voice's gain times a per-beat envelope, but the stem's notes differ (SOLTEIRA
v006: per-note render/stem level -3.8 .. +7.1 dB, 5th..95th percentile). ``note_dynamics.py`` (lead/chords) predicts what
a grain plays; a bass note loops, glides, is choked and carries a sine layer, so here the level is not predicted: the
calibration loop already renders the BASS channel alone (``bass_solo.py``), and each note's window of that render is
compared with the same window of the bass stem.

    generator   summary ``bass_notes`` [[key, t0, t1]] (song seconds) + ``bass_sig`` (the transcription + tempo + bars)
    bass_solo   ``--notes summary``: ratio per key = rms(stem) / rms(solo render) over the note's window
    calibrator  ``compose``: previous multiplier x this ratio (median-normalised: the voice's overall level stays with
                bass-mult), kept in the env-correction JSON under ``bass_notes``
    generator   the next piece writes them as ``.velocity()`` parallel to the note arrays (only for the same ``sig``)

A note without a measurement (first iteration, silent window, another track's correction) plays at 1.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from note_dynamics import parse_slots, robust_clamp

KEY_GRID = 96          # note key positions per bar (finer than any token the generator writes)
MIN_NOTES = 4          # fewer measured notes have no meaningful median


def signature(midi: Path, bpm: float, nbars: int) -> str:
    """Identity of the note material a correction was measured on (a neighbour's or another tempo's never applies)."""
    h = hashlib.sha1(Path(midi).read_bytes() if Path(midi).is_file() else b"")
    h.update(f"{bpm:.3f}:{nbars}".encode())
    return h.hexdigest()[:12]


def _key(slot) -> str:
    return f"{round((slot.bar + slot.start) * KEY_GRID)}:{slot.pitches[0]}"


def notes(voices: list[list[str]], bpm: float, late: float = 0.0) -> list[list]:
    """[[key, t0, t1]] in song seconds for every note of the parallel bar arrays (``late`` in cycles = bars)."""
    bar_s = 240.0 / bpm
    out = []
    for bars in voices:
        for row in parse_slots(bars or []) or []:
            for s in row:
                if s is not None:
                    t0 = (s.bar + s.start + late) * bar_s
                    out.append([_key(s), round(t0, 4), round(t0 + s.dur * bar_s, 4)])
    return sorted(out, key=lambda n: n[1])


def velocity_bars(bars: list[str], vel: dict[str, float]) -> list[str] | None:
    """Per-bar velocity strings mirroring ``bars``; None when the bars cannot be parsed or no note has a value."""
    parsed = parse_slots(bars or [])
    if not parsed or not any(s is not None and _key(s) in vel for row in parsed for s in row):
        return None
    out = []
    for bar, row in zip(bars, parsed):
        toks = []
        for tok, sl in zip(bar.split(), row):
            w = tok[tok.rfind("@"):] if "@" in tok else ""
            toks.append(f"~{w}" if sl is None else f"{vel.get(_key(sl), 1.0):.3g}{w}")
        out.append(" ".join(toks))
    return out


def ratios(stem: np.ndarray, solo: np.ndarray, sr: int, note_list: list[list]) -> dict[str, float]:
    """{key: rms(stem) / rms(solo)} over each note's window; windows silent on either side are left out."""
    out: dict[str, float] = {}
    for key, t0, t1 in note_list:
        a, b = int(t0 * sr), int(t1 * sr)
        s, r = stem[a:b], solo[a:b]
        if s.size < 2 or r.size < 2:
            continue
        rs, rr = float(np.sqrt(np.mean(np.square(s)))), float(np.sqrt(np.mean(np.square(r))))
        if rs > 1e-5 and rr > 1e-5:
            out[key] = rs / rr
    return out


def compose(prev: dict[str, float] | None, measured: dict[str, float], lo: float, hi: float) -> dict[str, float] | None:
    """Next multipliers: previous x this render's (median-normalised, outlier-clamped) stem/render ratio, bounded to
    [lo, hi]. None when fewer than MIN_NOTES notes were measured."""
    if len(measured) < MIN_NOTES:
        return None
    keys = sorted(measured)
    v = np.array([measured[k] for k in keys], dtype=float)
    v = robust_clamp(v / np.median(v))
    new = dict(prev or {})
    for k, x in zip(keys, v):
        new[k] = round(float(np.clip(new.get(k, 1.0) * x, lo, hi)), 4)
    return new
