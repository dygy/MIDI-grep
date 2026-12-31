#!/usr/bin/env python3
"""Per-bar level of one voice group, measured on the render: the voice rendered alone against its own stem.

The generator's loudness envelope follows the stem's SHAPE, but what comes out also depends on the hits, velocities and
samples played inside it. A bar whose stem-to-render level differs from the typical bar by more than the noise (how far
the two halves of one bar disagree) gets that ratio as a gain multiplier; every other bar keeps 1. The overall level is
not this module's job (the ratios are relative to the median bar).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from calibrate_dynamic import ENV_HI, ENV_LO
from calibrate_loop import noise
from solo_stems import solo_code

SOUNDING = 0.1          # a half-bar sounds when its RMS is within 20 dB of the loud (p95) half-bars
NOISE_SIGMAS = 2.0
JND_DB = 1.0            # smallest level step a listener hears: a smaller difference is never written


def _half_bar_db(path: Path, bpm: float, nbars: int) -> tuple[np.ndarray, np.ndarray]:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    half = 120.0 / bpm * sr
    rms = np.array([np.sqrt(np.mean(seg ** 2)) if (seg := y[int(i * half):int((i + 1) * half)]).size else 0.0
                    for i in range(2 * nbars)])
    return 20 * np.log10(rms + 1e-12), rms > np.percentile(rms, 95) * SOUNDING


def bar_multipliers(stem: Path, solo: Path, bpm: float, nbars: int) -> list[float] | None:
    """One gain multiplier per bar, or None when no bar moves beyond the noise."""
    stem_db, stem_on = _half_bar_db(stem, bpm, nbars)
    solo_db, solo_on = _half_bar_db(solo, bpm, nbars)
    whole = (stem_on & solo_on).reshape(nbars, 2).all(axis=1)
    if not whole.any():
        return None
    diff = (stem_db - solo_db).reshape(nbars, 2)
    noise = float(np.median(np.abs(diff[whole, 0] - diff[whole, 1]))) / 2
    bar = diff.mean(axis=1)
    moved = bar - np.median(bar[whole])
    out = [round(float(np.clip(10 ** (m / 20), ENV_LO, ENV_HI)), 4)
           if on and abs(m) > max(NOISE_SIGMAS * noise, JND_DB) else 1.0
           for m, on in zip(moved, whole)]
    return None if all(v == 1.0 for v in out) else out


VOICES = {"drums": "drums", "melodic": "lead"}     # solo group (solo_stems.py) -> env-correction voice


def env_with_curves(env: Path, stems: Path, prefix: Path, bpm: float, nbars: int) -> dict | None:
    """The env-correction document ``env`` (may not exist) with each voice's measured curve multiplied in; the solo
    renders are ``<prefix>.<group>.wav``. None when no voice moves."""
    doc = json.loads(env.read_text()) if env.exists() else {"bars": nbars, "voices": {}}
    moved = False
    for group, voice in VOICES.items():
        solo, stem = Path(f"{prefix}.{group}.wav"), stems / f"{group}.wav"
        if not (solo.exists() and stem.exists()):
            continue
        curve = bar_multipliers(stem, solo, bpm, nbars)
        if curve is None:
            continue
        old = doc["voices"].get(voice) or [1.0]
        old = (old + old[-1:] * nbars)[:nbars]
        doc["voices"][voice] = [round(a * b, 4) for a, b in zip(old, curve)]
        print(f"voice-dynamics: {voice} level set on {sum(v != 1.0 for v in curve)}/{nbars} bars")
        moved = True
    return doc if moved else None


def keeps(before: Path, after: Path, noise: float) -> bool:
    """Neither the overall nor the section-aware score of ``after`` is under ``before`` by more than ``noise``."""
    a, b = (json.loads(p.read_text())["comparison"] for p in (before, after))
    return all(b.get(k, 0.0) >= a.get(k, 0.0) - noise for k in ("overall_similarity", "section_aware_similarity"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solo", help="write <prefix>.<group>.strudel for drums and melodic")
    s.add_argument("--strudel", type=Path, required=True)
    s.add_argument("--prefix", type=Path, required=True)
    e = sub.add_parser("env", help="exit 0 and write --out when a voice moves, exit 3 when none does")
    for flag in ("--env", "--stems-dir", "--prefix", "--out"):
        e.add_argument(flag, type=Path, required=True)
    e.add_argument("--bpm", type=float, required=True)
    e.add_argument("--bars", type=int, required=True)
    k = sub.add_parser("keep", help="exit 0 keep, exit 3 drop")
    k.add_argument("--before", type=Path, required=True)
    k.add_argument("--after", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "solo":
        code = args.strudel.read_text()
        for group in VOICES:
            solo = solo_code(code, group)
            if solo:
                Path(f"{args.prefix}.{group}.strudel").write_text(solo)
        return 0
    if args.cmd == "env":
        doc = env_with_curves(args.env, args.stems_dir, args.prefix, args.bpm, args.bars)
        if doc is None:
            return 3
        args.out.write_text(json.dumps(doc))
        return 0
    return 0 if keeps(args.before, args.after, noise()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
