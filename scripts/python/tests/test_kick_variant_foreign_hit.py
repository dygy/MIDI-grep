# @layer: unit
# @spec: 003-editable-strudel-generation
# @regression
"""A kick variant must not bake in the next hit of another class (fix variants-replay-foreign-hits).

A variant is re-triggered wherever the pattern plays it; a hat or clap cut into its tail then sounds in bars that have
none (SOLTEIRA bar 20: hats at steps 3, 7, 11, 15 the stem does not play). Single renders, mix onset_f1 with the
fix: SOLTEIRA 0.795 -> 0.830, Regime CLT 0.855 -> 0.905, Dumb Blond Bitches 0.914 -> 0.926, four others within 0.006.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import drum_oneshots as DO  # noqa: E402

SR = 44100


def _stem() -> tuple[np.ndarray, list[dict]]:
    """12 kicks (two pitches) 0.5 s apart, a high noise burst 0.25 s after each."""
    rng = np.random.default_rng(0)
    y = np.zeros(int(6.5 * SR), np.float32)
    hits = []
    for i in range(12):
        t = 0.1 + 0.5 * i
        n = int(0.4 * SR)
        x = np.arange(n) / SR
        y[int(t * SR):int(t * SR) + n] += (0.8 * np.sin(2 * np.pi * (50 if i % 2 else 80) * x) * np.exp(-8 * x))
        m = int(0.03 * SR)
        y[int((t + 0.25) * SR):int((t + 0.25) * SR) + m] += 0.3 * rng.standard_normal(m) * np.linspace(1, 0, m)
        hits += [{"time": t, "type": "bd"}, {"time": t + 0.25, "type": "hh"}]
    return y, hits


def test_variants_end_before_the_next_foreign_hit() -> None:
    y, hits = _stem()
    shots = DO.cut_variants(y, SR, hits, "bd")
    assert len(shots) >= 2
    assert max(len(x) for x in shots) / SR == pytest.approx(0.25, abs=0.01)


def test_a_foreign_hit_on_the_kicks_own_attack_does_not_cut_it() -> None:
    y, hits = _stem()
    hits += [{"time": h["time"] + 0.02, "type": "hh"} for h in hits if h["type"] == "bd"]
    assert min(len(x) for x in DO.cut_variants(y, SR, hits, "bd")) / SR > 0.2
