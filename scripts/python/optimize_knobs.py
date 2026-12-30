#!/usr/bin/env python3
"""Derivative-free search over the generator's knobs, run by scripts/auto-calibrate.sh ``--optimize N`` AFTER the
calibration loop. The loop's BEST is row ``opt_0`` of optimize.tsv (same columns as iters.tsv); every candidate is
generated, rendered, compared and gated by the driver exactly like a calibration step, and appended to the same file.
This module only proposes (``ask``) and judges (``winner``); the tsv is the whole state.

Search box: every knob calibrate_dynamic.py moves in that mode, bounded by the calibrator's own limits (absolute ones
where it has them; else its largest single step around the start). master_gain is held: the calibrator holds it and the
loudness stage (mix_dynamics.py) owns the level. Synth-only levers are held in sample-instrument mode.

Search value of a render: the mean of (smallest gate margin, mean margin of overall and section-aware) - the binding
floor weighs most, the other score is not ignored. A candidate replaces the BEST only if its margin or overall is higher
by more than calibration noise (a FAIL -> PASS flip inside noise is not a gain), the loop's own rule agrees
(calibrate_loop.improves: never PASS -> FAIL) and the mean of the two scores does not drop beyond noise.

Usage:
  optimize_knobs.py init   --meta m.json --mode M --knobs "<12>" --gen-summary gen.json --budget N
  optimize_knobs.py ask    --meta m.json --tsv optimize.tsv      -> "EVAL <12 knobs>" | "DONE"
  optimize_knobs.py winner --tsv optimize.tsv                    -> "<tag>"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Generator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm, qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_dynamic as CD  # noqa: E402  (the lever ranges)
import calibrate_loop as CL  # noqa: E402  (noise + the BEST rule)

NAMES = ("bass_mult", "sub_gain", "cal_lead", "lead_lpf", "hat_gain", "master_gain", "bass_lpf", "lead_hpf", "sub_up",
         "kick_boom", "drum_lpf", "lead_clip")
INTEGER = {"lead_lpf", "bass_lpf", "lead_hpf", "drum_lpf"}
LEAD_LPF_RANGE = (3500.0, 9000.0)     # calibrate_dynamic's clamp on the lead low-pass
CAL_LEAD_RANGE = (0.4, 3.0)           # ... and on cal-lead


# ---------------------------------------------------------------- the box
@dataclass(frozen=True, slots=True)
class Dim:
    name: str
    lo: float
    hi: float
    start: float
    log: bool

    def encode(self, v: float) -> float:
        v = min(self.hi, max(self.lo, v))
        if self.log:
            return math.log(v / self.lo) / math.log(self.hi / self.lo)
        return (v - self.lo) / (self.hi - self.lo)

    def decode(self, u: float) -> float:
        u = min(1.0, max(0.0, u))
        return self.lo * (self.hi / self.lo) ** u if self.log else self.lo + u * (self.hi - self.lo)


def build_dims(knobs: list[float], mode: str, gen: dict) -> list[Dim]:
    """The free dimensions for these start knobs. ``gen`` is the generator summary of the start piece (effective
    cutoffs and the material's bounds)."""
    k = dict(zip(NAMES, knobs))
    step_lo, step_hi = CD.VOICE_STEP_LO, CD.VOICE_STEP_HI
    out: list[Dim] = []

    def add(name: str, lo: float, hi: float, start: float, log: bool = True) -> None:
        lo, hi = min(lo, start), max(hi, start)       # the start is always inside its own box
        if hi - lo > 1e-9 and (not log or lo > 0):
            out.append(Dim(name, lo, hi, start, log))

    for name in ("bass_mult", "sub_gain"):
        add(name, k[name] * step_lo, k[name] * step_hi, k[name])
    add("cal_lead", max(CAL_LEAD_RANGE[0], k["cal_lead"] * step_lo), min(CAL_LEAD_RANGE[1], k["cal_lead"] * step_hi),
        k["cal_lead"])
    add("lead_lpf", *LEAD_LPF_RANGE, k["lead_lpf"])
    add("hat_gain", 0.0, max(1.0, k["hat_gain"] * step_hi), k["hat_gain"], log=False)
    add("sub_up", 0.0, float(gen.get("sub_up_max", 1.0)), k["sub_up"], log=False)
    if mode != "synth":
        return out
    bl, note_max = float(gen.get("bass_lpf") or 0), float(gen.get("bass_note_max_hz") or 0)
    if bl > 0 and note_max > 0:
        add("bass_lpf", math.ceil(2 * note_max), max(bl, float(gen.get("bass_lpf_analysis") or bl)), bl)
    lh, note_min = float(gen.get("lead_hpf") or 0), float(gen.get("lead_note_min_hz") or 0)
    if lh > 0 and note_min > 0:
        add("lead_hpf", math.ceil(note_min), max(lh, CD.LOW_MID_TOP_HZ), lh)
    if k["kick_boom"] > 0:                              # 0 = the voice has no measured boom: nothing to search
        add("kick_boom", 0.0, k["kick_boom"] * step_hi, k["kick_boom"], log=False)
    add("drum_lpf", CD.DRUM_LPF_FLOOR_HZ, CD.DRUM_LPF_OPEN_HZ, k["drum_lpf"] or CD.DRUM_LPF_OPEN_HZ)
    clip = k["lead_clip"] or CD.LEAD_CLIP_DEFAULT
    add("lead_clip", clip * step_lo, clip * step_hi, clip)
    return out


def knobs_at(u: np.ndarray, dims: list[Dim], start: list[float]) -> list[float]:
    """The 12 knobs of unit-cube point ``u``; a dimension left at its start keeps the start knob exactly (0 = "generator
    default" stays 0)."""
    k = dict(zip(NAMES, start))
    for d, x in zip(dims, u):
        if abs(float(x) - d.encode(d.start)) < 1e-9:
            continue
        v = d.decode(float(x))
        if d.name == "drum_lpf" and v >= CD.DRUM_LPF_OPEN_HZ - 0.5:
            v = 0.0
        k[d.name] = v
    return [k[n] for n in NAMES]


def format_knobs(knobs: list[float]) -> str:
    return " ".join(str(int(round(v))) if n in INTEGER else f"{v:.4g}" for n, v in zip(NAMES, knobs))


def point_of(params: str, dims: list[Dim]) -> np.ndarray:
    k = dict(zip(NAMES, (float(x) for x in params.split())))
    if k.get("drum_lpf") == 0:
        k["drum_lpf"] = CD.DRUM_LPF_OPEN_HZ
    return np.array([d.encode(k[d.name] or d.start) if d.name in ("bass_lpf", "lead_hpf", "lead_clip") else
                     d.encode(k[d.name]) for d in dims])


# ---------------------------------------------------------------- scoring
def rows_with_gate(tsv: Path) -> list[tuple[CL.Row, str]]:
    return [(CL.Row(ln), ln.split("\t")[3]) for ln in tsv.read_text().splitlines() if ln.strip()]


def value(row: CL.Row, gate_out: str) -> float:
    """See module docstring. ``gate_out`` = gate_margin.py's line: margin PASS|FAIL overall sa floor sa_floor."""
    g = gate_out.split()
    if row.margin is None or len(g) < 6:
        raise ValueError(f"{row.tag}: no gate line - the optimizer needs the floors")
    over = [float(g[2]) - float(g[4])]
    if g[3] != "-" and g[5] != "-":
        over.append(float(g[3]) - float(g[5]))
    return (row.margin + sum(over) / len(over)) / 2


def accepts(cand: CL.Row, best: CL.Row, noise: float) -> bool:
    mean = lambda r: (r.overall + r.sa) / 2  # noqa: E731
    gain = max(cand.margin - best.margin, cand.overall - best.overall)
    return gain > noise and CL.improves(cand, best, noise) and mean(cand) >= mean(best) - noise


def winner(rows: list[CL.Row], noise: float) -> CL.Row:
    best = rows[0]
    for r in rows[1:]:
        if accepts(r, best, noise):
            best = r
    return best


# ---------------------------------------------------------------- the search
# GP + trust region, chosen by measurement (SOLTEIRA sample-instrument, 40 renders each, search value over the start):
# GP +0.0031 (almost all of it by render 15), CMA-ES +0.0024 (only at render 40), one-knob pattern search +0.0009.
Search = Generator[np.ndarray, float, None]


def _kernel(a: np.ndarray, b: np.ndarray, ls: np.ndarray) -> np.ndarray:
    r = np.sqrt(np.maximum(0.0, (((a[:, None, :] - b[None, :, :]) / ls) ** 2).sum(-1)))
    return (1 + math.sqrt(5) * r + 5 * r * r / 3) * np.exp(-math.sqrt(5) * r)      # Matern 5/2


def gp_posterior(x: np.ndarray, y: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GP regression (Matern 5/2, one length scale per dimension, fitted noise) at ``q``; ``y`` standardised inside."""
    mean, sd = float(y.mean()), float(y.std()) or 1.0
    z = (y - mean) / sd
    d = x.shape[1]

    def nll(t: np.ndarray) -> float:
        k = _kernel(x, x, np.exp(t[:d])) + math.exp(t[d]) * np.eye(len(x))
        c = cho_factor(k, lower=True)
        # weak prior on the length scales (log-normal at half the cube): a few points cannot identify d of them
        return float(0.5 * z @ cho_solve(c, z) + np.log(np.diag(c[0])).sum() + 0.5 * ((t[:d] - math.log(0.5)) ** 2).sum())

    t0 = np.r_[np.full(d, math.log(0.5)), math.log(1e-3)]
    t = minimize(nll, t0, method="L-BFGS-B", bounds=[(math.log(0.05), math.log(4.0))] * d + [(math.log(1e-6), math.log(0.3))],
                 options={"maxiter": 60}).x
    ls, nv = np.exp(t[:d]), math.exp(t[d])
    c = cho_factor(_kernel(x, x, ls) + nv * np.eye(len(x)), lower=True)
    ks = _kernel(q, x, ls)
    mu = ks @ cho_solve(c, z)
    var = np.maximum(1e-12, 1.0 - np.einsum("ij,ji->i", ks, cho_solve(c, ks.T)))
    return mean + sd * mu, sd * np.sqrt(var)


def gp_trust(x0: np.ndarray, f0: float, noise: float, seed: int) -> Search:
    """Bayesian optimisation in a trust region around the incumbent (TuRBO-1, one point per step): expected improvement
    over random points of the box, the box doubled after 3 successes and halved after max(4, d/2) failures."""
    rng = np.random.default_rng(seed)
    d = len(x0)
    xs, ys = [x0.copy()], [f0]
    side, good, bad = 0.4, 0, 0
    init = qmc.LatinHypercube(d, seed=seed).random(min(d, 6))
    while True:
        best = int(np.argmax(ys))
        lo, hi = np.clip(xs[best] - side / 2, 0, 1), np.clip(xs[best] + side / 2, 0, 1)
        if len(xs) <= len(init):
            x = lo + init[len(xs) - 1] * (hi - lo)
        else:
            pool = lo + qmc.Sobol(d, seed=int(rng.integers(2**31))).random(1024) * (hi - lo)
            keep = rng.random((len(pool), d)) > min(1.0, 4 / d)         # perturb ~4 knobs at a time in high dimension
            keep[np.arange(len(pool)), rng.integers(d, size=len(pool))] = False
            pool = np.where(keep, xs[best], pool)
            mu, sd = gp_posterior(np.array(xs), np.array(ys), pool)
            z = (mu - ys[best]) / sd
            x = pool[int(np.argmax(sd * (z * norm.cdf(z) + norm.pdf(z))))]
        y = yield x
        if y > ys[best] + noise / 4:
            good, bad = good + 1, 0
        else:
            good, bad = 0, bad + 1
        if len(xs) > len(init):
            if good >= 3:
                side, good = min(0.8, side * 2), 0
            elif bad >= max(4, d // 2):
                side, bad = side / 2, 0
                if side < 0.05:
                    side = 0.4
        xs.append(x); ys.append(y)


def next_point(x0: np.ndarray, f0: float, seen: list[float], noise: float, seed: int = 0) -> np.ndarray:
    """Replay the (deterministic) search over the values already measured and return its next proposal."""
    search = gp_trust(x0, f0, noise, seed)
    x = next(search)
    for v in seen:
        x = search.send(v)
    return x


# ---------------------------------------------------------------- CLI
@dataclass(slots=True)
class Meta:
    budget: int
    start: list[float]
    dims: list[Dim]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Meta:
        d = json.loads(path.read_text())
        return cls(d["budget"], d["start"], [Dim(**x) for x in d["dims"]])


def ask(meta: Meta, tsv: Path, noise: float) -> str:
    rows = rows_with_gate(tsv)
    if len(rows) > meta.budget or not meta.dims:       # row 0 is the start, not a render of this stage
        return "DONE"
    x0 = np.array([d.encode(d.start) for d in meta.dims])
    values = [value(r, g) for r, g in rows]
    u = next_point(x0, values[0], values[1:], noise)
    return "EVAL " + format_knobs(knobs_at(u, meta.dims, meta.start))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init"); i.add_argument("--meta", type=Path, required=True); i.add_argument("--mode", required=True)
    i.add_argument("--knobs", required=True); i.add_argument("--gen-summary", type=Path, required=True)
    i.add_argument("--budget", type=int, required=True)
    a_ = sp.add_parser("ask"); a_.add_argument("--meta", type=Path, required=True); a_.add_argument("--tsv", type=Path, required=True)
    w = sp.add_parser("winner"); w.add_argument("--tsv", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "init":
        knobs = [float(x) for x in a.knobs.split()]
        knobs += [0.0] * (len(NAMES) - len(knobs))
        dims = build_dims(knobs, a.mode, json.loads(a.gen_summary.read_text()))
        Meta(a.budget, knobs, dims).save(a.meta)
        print(f"{len(dims)} knobs: " + ", ".join(f"{d.name} {d.lo:.4g}..{d.hi:.4g}" for d in dims))
    elif a.cmd == "ask":
        print(ask(Meta.load(a.meta), a.tsv, CL.noise()))
    elif a.cmd == "winner":
        print(winner([r for r, _ in rows_with_gate(a.tsv)], CL.noise()).tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
