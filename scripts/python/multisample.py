#!/usr/bin/env python3
"""multisample.py - which take of a sampled pitch each written note plays (sample-instrument bass / lead / chords).

A stem instrument holds, per pitch, a main sample and - where the pitch sounds different through the song - further
takes (``pitched_grains.select_variants``; samples.json ``"note": [main, take 1, ...]``). Every written note gets the
take whose spectrum, played at the written pitch, is closest to the stem over that note. It is written as ``.n()``
parallel to the note arrays (Strudel's sample index; 0 = the main sample). Levels stay with the velocity patterns.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bass_shape import _label_midi
from note_dynamics import Slot, parse_slots
from pitched_grains import semitone_profile


class Takes:
    """The takes of one instrument; a pitch plays the NEAREST key's (first key wins a tie, as Strudel does)."""

    def __init__(self, samples_json: Path, instrument: str):
        import soundfile as sf
        data = json.loads(Path(samples_json).read_text())
        self.keys: list[tuple[int, list[tuple[np.ndarray, int]]]] = []
        for key, files in (data.get(instrument) or {}).items():
            midi = None if str(key).startswith("_") else _label_midi(str(key))
            if midi is None:
                continue
            paths = [Path(samples_json).parent / f for f in (files if isinstance(files, list) else [files])]
            if not all(p.exists() for p in paths):
                continue
            takes = []
            for p in paths:
                y, sr = sf.read(str(p))
                takes.append((y if y.ndim == 1 else y.mean(axis=1), sr))
            self.keys.append((midi, takes))

    @property
    def count(self) -> int:
        """The most takes any pitch has (1 = a single-sample instrument)."""
        return max((len(t) for _, t in self.keys), default=1)

    def nearest(self, pitch: int):
        return min(self.keys, key=lambda k: abs(k[0] - pitch)) if self.keys else None

    def similarity(self, pitch: int, n: int, ref: np.ndarray, sr: int) -> float:
        """Cosine between the stem window ``ref`` and take ``n`` of ``pitch`` as Strudel plays it (sped to the pitch)."""
        midi, takes = self.nearest(pitch)
        y, ysr = takes[n % len(takes)]
        step = 2 ** ((pitch - midi) / 12) * ysr / sr
        t = np.arange(len(ref)) * step
        played = np.interp(t[t < len(y)], np.arange(len(y)), y)
        return float(semitone_profile(played, sr, len(ref)) @ semitone_profile(ref, sr, len(ref)))


def choose(stem: np.ndarray, sr: int, bpm: float, takes: Takes, voices: dict[str, list[str]]
           ) -> dict[str, list[str]] | None:
    """{voice: per-bar ``.n()`` strings mirroring the voice's bars}; None when every note plays the main sample (the
    piece is then written without ``.n``). ``stem`` is the instrument's own stem on the bars' time axis; a chord takes
    one index for all its pitches."""
    if takes.count < 2:
        return None
    bar_s = 240.0 / bpm
    cache: dict[tuple, int] = {}

    def pick(s: Slot) -> int:
        a = int((s.bar + s.start) * bar_s * sr)
        ref = stem[a:a + max(1, int(s.dur * bar_s * sr))]
        if len(ref) < 2 or not np.any(ref):
            return 0
        key = (a, len(ref), tuple(s.pitches))
        if key not in cache:
            options = max(len(takes.nearest(p)[1]) for p in s.pitches)
            scores = [sum(takes.similarity(p, n, ref, sr) for p in s.pitches) for n in range(options)]
            cache[key] = int(np.argmax(scores))
        return cache[key]

    out: dict[str, list[str]] = {}
    used = False
    for name, bars in voices.items():
        rows = parse_slots(bars or [])
        if not rows:
            continue
        strings = []
        for bar, row in zip(bars, rows):
            toks = []
            for tok, sl in zip(bar.split(), row):
                w = tok[tok.rfind("@"):] if "@" in tok else ""
                n = pick(sl) if sl is not None else 0
                used = used or n > 0
                toks.append(f"~{w}" if sl is None else f"{n}{w}")
            strings.append(" ".join(toks))
        out[name] = strings
    return out if used else None
