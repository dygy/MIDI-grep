#!/usr/bin/env python3
"""Track features -> starting knobs of the synth calibration loop (a warm-start source of ``calibration_memory``).

The nearest-neighbour warm start copies ONE track's best knobs. This takes the per-knob median of the best knobs of
the K nearest recorded tracks instead. Features are what is measured before any render: tempo (folded to one octave),
the 6 band shares and the spectral centroid of the instrumental, each standardised over the recorded pool.

SYNTH ONLY. Measured 2027-01-01 on 9 tracks, each left out of its own model, neighbour start -> this one, synth:
first render +0.036 mean overall, calibrated best +0.024 (worst track -0.003), 6.2 -> 4.9 renders. In
sample-instrument it gained +0.002 with the same number of renders and lost 0.010 on one track (Enter), so that
mode keeps the neighbour start. Predicted: the knobs the neighbour start copies, plus the sub-sine split (the
neighbour start zeroes it; 0 vs the recorded bests' mostly 1 in synth cost renders); every other knob starts at 0.
"""
from __future__ import annotations

import math
import statistics

BANDS = ("sub_bass", "bass", "low_mid", "mid", "high_mid", "high")
K = 5                       # also the smallest pool the model answers for: fewer recorded tracks = neighbour start
MODES = ("synth",)          # where it beat the neighbour start by measurement (module doc)
PREDICTED = ("bass_mult", "sub_gain", "cal_lead", "lead_lpf", "hat_gain", "master_gain", "sub_up")
LOG_KNOBS = ("bass_mult", "sub_gain", "cal_lead", "lead_lpf", "master_gain")     # multiplicative: median in log
_SHARE_FLOOR = 1e-3         # a band share below 0.1 % is silence for a mix decision
_FOLD_LOW = 90.0            # tempo features live in [90, 180): half/double-time reads are one tempo


def features(bpm: float, bands: dict | None, centroid: float) -> list[float] | None:
    """None when a feature is missing (the caller falls back to the neighbour start)."""
    if not bpm or bpm <= 0 or not bands or not centroid or centroid <= 0:
        return None
    while bpm >= 2 * _FOLD_LOW:
        bpm /= 2
    while bpm < _FOLD_LOW:
        bpm *= 2
    return [math.log(bands.get(b, 0.0) + _SHARE_FLOOR) for b in BANDS] + [math.log(bpm), math.log(centroid)]


def nearest(query: list[float], pool: dict[str, list[float]], k: int = K) -> list[str]:
    """The k pool tracks closest to query (euclidean over features standardised on the pool; ties by name)."""
    cols = list(zip(*pool.values()))
    mu = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1.0 for c in cols]
    z = lambda v: [(x - m) / s for x, m, s in zip(v, mu, sd)]
    q = z(query)
    return sorted(pool, key=lambda t: (math.dist(q, z(pool[t])), t))[:k]


def combine(bests: list[dict]) -> dict[str, float]:
    """Per-knob median of the neighbours' best knobs; every knob outside PREDICTED is 0 (re-measured by the loop)."""
    out = {}
    for name in PREDICTED:
        v = [float(b[name]) for b in bests]
        if name in LOG_KNOBS and min(v) > 0:
            out[name] = math.exp(statistics.median(math.log(x) for x in v))
        else:
            out[name] = statistics.median(v)
    return out
