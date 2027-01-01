#!/usr/bin/env python3
"""Control logic of the calibration loop (scripts/auto-calibrate.sh): which iteration is best, whether to stop,
where the next step starts from and how long it is. Kept out of bash so it is testable.

Rules (all comparisons use ``NOISE`` = eval/thresholds.yaml ``calibration_noise``, MEASURED: see there):
  * ranking     passing the gate beats failing; among equals the larger minimum margin wins UNLESS the margins
                differ by <= NOISE (a tie), in which case higher overall wins, then higher section-aware.
  * regression  a step whose result is worse than the best so far beyond NOISE (same rule). The next step does
                not continue from it: it starts again from the BEST knobs along the same proposed direction with
                a shorter step, alpha = alpha_trial * sqrt(NOISE / drop). Derivation: the loss along the step is
                taken as quadratic (zero slope at the start, the conservative case), so the step whose loss
                equals NOISE is sqrt(NOISE/drop) of the one that lost ``drop``. Derived from the observed
                response, not a constant.
  * stopping    PATIENCE consecutive steps that did not beat the best-so-far beyond NOISE, or MAX_ITERS iterations
                (the caller's ``--iters N`` replaces MAX_ITERS as the hard cap).

Subcommands (stdout is machine-read by auto-calibrate.sh):
  max-iters | patience | cap <track|model|neighbour|seed|cold>   (cap: the budget a warm start earns, WARM_ITERS)
  select <iters.tsv>                      -> best tag
  next   <iters.tsv> --cap N              -> "STOP <reason>" | "CONTINUE <parent-tag> <alpha>"
  blend  --parent "<9|10 knobs>" --prop "<9|10 knobs>" --eff "<bass_lpf lead_hpf>" --alpha A -> the same count
         (BM SG CL LLPF HG MG BL LH SU [KB]; SU = fraction 0..1 of the sub-sine layer an octave up, KB = kick-boom scale)
  blend-env --used <json|-> --new <json> --alpha A --out <json>
  leadfit <palette.tsv> <trial.tsv> -> "keep|palette <tag>": the synth lead-fit trial (fitted oscillator lead vs the
         palette lead of the BEST render); kept only if overall > palette + noise and section-aware >= palette - 0.005.
  shape  <iters.tsv> <best-tag> <shape.tsv> -> "<winner-shape> <winner-tag>": the bass-shape trial (the BEST knobs
         rendered once with the other --bass-shape). The non-default shape wins only if it improves on the default
         one beyond NOISE (same rule as a step); a tie keeps the default.
iters.tsv columns: tag overall margin gate_out params envused sa parent alpha shape
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# PATIENCE = 2: the smallest K that has seen both a full step and the reduced-step retry that follows a
# regression fail to beat the best (K=1 would stop right after the revert, before the shorter step is tried).
PATIENCE = 2
# MAX_ITERS = 8: the repo's VAGABUNDO/Regime runs reached their best by iteration 3-5 at ~1.5 min per
# generate+render+compare; 8 leaves room for a revert-and-retry cycle or two and bounds a mode to ~12 min.
MAX_ITERS = 8
# WARM_ITERS = 3: a warm start (this track's own recorded best, or the nearest recorded track's) renders that best
# as cal1 and needs only a verifying step plus one correction; the observed warm-vs-cold cost was 5-8 renders.
# 3 = cal1 + the two steps PATIENCE needs to see (a full step and the shortened retry after a regression).
WARM_ITERS = 3
WARM_SOURCES = ("track", "model", "neighbour")      # sources that earn the short budget; "seed" / "cold" run the full MAX_ITERS
FIELDS = ("tag", "overall", "margin", "gate_out", "params", "envused", "sa", "parent", "alpha", "shape")
SHAPES = ("stem", "off")        # generate_dynamic_strudel.py --bass-shape; the first is the generator default (wins ties)


def iteration_cap(source: str) -> int:
    """Iteration budget implied by where cal1's knobs came from (see WARM_ITERS)."""
    return min(WARM_ITERS, MAX_ITERS) if source in WARM_SOURCES else MAX_ITERS


def noise() -> float:
    if os.environ.get("AC_NOISE"):          # tests
        return float(os.environ["AC_NOISE"])
    import yaml
    thr = yaml.safe_load((ROOT / "eval" / "thresholds.yaml").read_text())
    if "calibration_noise" not in thr:
        raise SystemExit("eval/thresholds.yaml has no calibration_noise")
    return float(thr["calibration_noise"])


class Row:
    def __init__(self, line: str):
        f = line.rstrip("\n").split("\t")
        f += [""] * (len(FIELDS) - len(f))
        d = dict(zip(FIELDS, f))
        self.tag = d["tag"]
        self.overall = float(d["overall"])
        self.margin = None if d["margin"] == "n/a" else float(d["margin"])
        g = d["gate_out"].split()
        self.passed = None if self.margin is None or len(g) < 2 else g[1] == "PASS"
        self.sa = float(d["sa"]) if d["sa"] not in ("", "n/a", "-") else 0.0
        self.alpha = float(d["alpha"]) if d["alpha"] else 1.0
        self.shape = d["shape"] if d["shape"] in SHAPES else SHAPES[0]
        self.params = d["params"].split()
        self.parent = d["parent"] if d["parent"] not in ("", "-") else None


# Index of the sine layer's octave-up fraction (--sub-up, "ESU") in a row's knob vector (auto-calibrate.sh writes
# "BM SG CL LLPF HG MG BL LH ESU KB DL LC").
SPLIT_KNOB = 8


def split_only(r: Row, rows: list[Row]) -> bool:
    """r moved the sub/bass split and nothing else (calibrate_dynamic: a split step holds every other lever)."""
    parent = next((p for p in rows if p.tag == r.parent), None)
    if parent is None:
        return False
    a, b = r.params, parent.params
    n = max(len(a), len(b))
    a, b = a + ["0"] * (n - len(a)), b + ["0"] * (n - len(b))
    diff = [i for i in range(n) if a[i] != b[i]]
    return diff == [SPLIT_KNOB]


def rows_of(path: str) -> list[Row]:
    return [Row(ln) for ln in open(path) if ln.strip()]


def improves(a: Row, b: Row, n: float) -> bool:
    """a is better than b beyond noise."""
    if a.margin is not None and b.margin is not None:
        if a.passed != b.passed:
            return bool(a.passed)
        if abs(a.margin - b.margin) > n:
            return a.margin > b.margin
    return a.overall - b.overall > n


def drop(best: Row, t: Row, n: float) -> float:
    d = best.overall - t.overall
    if best.margin is not None and t.margin is not None:
        d = max(d, best.margin - t.margin)
    return max(d, n)


def select(rows: list[Row], n: float) -> Row:
    if all(r.margin is not None for r in rows):
        top = max(rows, key=lambda r: (bool(r.passed), r.margin))
        group = [r for r in rows if bool(r.passed) == bool(top.passed) and r.margin >= top.margin - n]
    else:
        group = rows        # gate unreadable somewhere: margins are not comparable, rank everything by overall
    return max(group, key=lambda r: (r.overall, r.sa))


def effective_cap(rows: list[Row], cap: int, promise: float | None, n: float) -> int:
    """The short warm-start budget holds only while cal1 reproduces what its source scored. A warm start that misses
    its promise by more than noise is a new search and gets the full MAX_ITERS (BibiBabydoll synth 2026-11-08: a
    neighbour's knobs promised 0.762, cal1 scored 0.687, and the 3-render budget ended with sub_bass/bass still
    +14.6 / -15.3 points off - the same split that is RED on 12 synth pieces)."""
    if promise is None or not rows or cap >= MAX_ITERS:
        return cap
    if rows[0].overall < promise - n:
        return MAX_ITERS
    # The short budget also assumes the source was at its optimum. A step that beats cal1 beyond noise while the best still
    # FAILS the gate shows it was not: the search is moving and only PATIENCE should end it (Sem Aliança synth 2026-11-14:
    # cal2 +0.020 over cal1, cal3 overshot, the cap stopped the loop at 3 renders while the calibrator's next step - the
    # secant of the two measured splits - was pending; the hand A/B at that split scored +0.008 over the kept best).
    best = select(rows, n)
    if best.passed is False and any(improves(r, rows[0], n) for r in rows[1:]):
        return MAX_ITERS
    return cap


def next_step(rows: list[Row], cap: int, patience: int, n: float, promise: float | None = None) -> tuple:
    cap = effective_cap(rows, cap, promise, n)
    best = select(rows, n)
    stall = 0
    free = 0        # flat split steps: they spend neither PATIENCE nor the cap (only MAX_ITERS bounds them)
    for i in range(len(rows)):
        prev_best = select(rows[:i], n) if i else None
        if i == 0 or improves(rows[i], prev_best, n):
            stall = 0
        elif split_only(rows[i], rows) and not improves(prev_best, rows[i], n):
            free += 1
            # A split step holds every other lever, so a flat one says nothing about them: it does not count toward
            # PATIENCE (SOLTEIRA synth 2026-12-29: cal2/cal3 moved only --sub-up, both flat, the loop stopped with the lead
            # low-pass at 3500 Hz and no hats - brightness 0.56 vs >= 0.94 on the references; those two levers by hand
            # gave 0.85 and overall +0.016). The warm-start cap counts it neither (the rerun: cap 3, three split steps,
            # brightness still 0.57). A regressing split step still counts; MAX_ITERS still bounds the loop.
        else:
            stall += 1
    if len(rows) >= MAX_ITERS or len(rows) - free >= cap:
        return ("STOP", f"iteration cap {cap} reached" + (f" ({free} flat split steps not counted)" if free else ""))
    if stall >= patience:
        return ("STOP", f"no improvement beyond noise {n:g} for {stall} consecutive steps")
    last = rows[-1]
    if last is not best and improves(best, last, n):
        alpha = last.alpha * math.sqrt(n / drop(best, last, n))
        return ("CONTINUE", best.tag, f"{alpha:.4f}")
    return ("CONTINUE", last.tag, "1")


def choose_shape(best: Row, trial: Row, n: float) -> Row:
    """Of the loop's BEST render and the other-bass-shape trial, the one to keep: the default shape unless the
    other improves on it beyond noise."""
    default, other = (best, trial) if best.shape == SHAPES[0] else (trial, best)
    return other if improves(other, default, n) else default


def choose_lead_fit(palette: Row, trial: Row, n: float) -> Row:
    """The fitted synth lead is kept only if its full-song overall beats the palette lead's by MORE than calibration
    noise AND its section-aware is no worse than the palette's minus that same noise AND it does not turn a palette
    lead that clears the eval-gate floors into one that misses them; otherwise the palette."""
    if palette.passed and trial.passed is False:
        return palette
    if trial.overall - palette.overall > n and trial.sa >= palette.sa - n:
        return trial
    return palette


def blend_knobs(parent: list[str], prop: list[str], eff: list[float], alpha: float) -> list[str]:
    out = []
    n = max(len(parent), len(prop))             # a shorter row (before KB / DL) reads them as 0
    parent, prop = list(parent) + ["0"] * (n - len(parent)), list(prop) + ["0"] * (n - len(prop))
    for i, (p, q) in enumerate(zip(parent, prop)):
        pf, qf = float(p), float(q)
        if i in (8, 9):                         # SU (octave-up fraction 0..1) / KB (kick-boom scale): magnitudes, blended like the others
            out.append(f"{pf + alpha * (qf - pf):.4g}")   # (0 and 1 print as before; no eff[] fallback: 0 is a real value)
            continue
        if i == 11:                             # LC (lead note clip, 0 = melodic_shape.LEAD_CLIP_DEFAULT): blended as a ratio
            if pf == qf:
                out.append(p)
                continue
            from melodic_shape import LEAD_CLIP_DEFAULT
            a, b = (pf or LEAD_CLIP_DEFAULT), (qf or LEAD_CLIP_DEFAULT)
            out.append(f"{math.exp(math.log(a) + alpha * (math.log(b) - math.log(a))):.4g}")
            continue
        if i == 10:                             # DL (drum low-pass Hz, 0 = open): a cutoff, blended in octaves; open = the top
            if pf == qf:                        # of the scored range (calibrate_dynamic.DRUM_LPF_OPEN_HZ), and back to 0 there
                out.append(p)
                continue
            from compare_audio import FREQ_BANDS   # lazy: only a blended DL step needs it
            top = float(FREQ_BANDS["high"][1])
            a, b = (pf if pf > 0 else top), (qf if qf > 0 else top)
            v = math.exp(math.log(a) + alpha * (math.log(b) - math.log(a)))
            out.append("0" if v >= top else str(int(round(v))))
            continue
        if i >= 6 and qf == pf:                 # BL / LH override untouched by the calibrator: keep (0 = default)
            out.append(p)
            continue
        base = pf if (i < 6 or pf > 0) else float(eff[i - 6])
        v = base + alpha * (qf - base)
        out.append(str(int(round(v))) if i in (3, 6, 7) else f"{v:.4g}")
    return out


def blend_env(used: dict | None, new: dict, alpha: float) -> dict:
    out = json.loads(json.dumps(new))
    lo, hi = new.get("clamp", [0.5, 2.0])
    for v, curve in new["voices"].items():
        u = (used or {}).get("voices", {}).get(v) or [1.0] * len(curve)
        if len(u) != len(curve):
            u = [1.0] * len(curve)
        out["voices"][v] = [round(max(lo, min(hi, (a ** (1 - alpha)) * (b ** alpha))), 4) for a, b in zip(u, curve)]
    notes = new.get("bass_notes")     # per-note bass multipliers (bass_dynamics.py): the same geometric blend
    if notes:
        old = (used or {}).get("bass_notes") or {}
        uv = old.get("vel", {}) if old.get("sig") == notes.get("sig") else {}
        out["bass_notes"]["vel"] = {k: round(max(lo, min(hi, (uv.get(k, 1.0) ** (1 - alpha)) * (b ** alpha))), 4)
                                    for k, b in notes["vel"].items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("max-iters")
    sp.add_parser("patience")
    c = sp.add_parser("cap"); c.add_argument("source", help="warm-start source: track | model | neighbour | seed | cold")
    sp.add_parser("noise")
    s = sp.add_parser("select"); s.add_argument("tsv")
    x = sp.add_parser("next"); x.add_argument("tsv"); x.add_argument("--cap", type=int, required=True)
    x.add_argument("--patience", type=int, default=None)
    x.add_argument("--promise", type=float, default=None,
                   help="overall the warm start's source scored (calibration_memory warm-start); see effective_cap")
    b = sp.add_parser("blend"); b.add_argument("--parent", required=True); b.add_argument("--prop", required=True)
    b.add_argument("--eff", default="0 0"); b.add_argument("--alpha", type=float, required=True)
    h = sp.add_parser("shape"); h.add_argument("tsv"); h.add_argument("best_tag"); h.add_argument("shape_tsv")
    lf = sp.add_parser("leadfit"); lf.add_argument("palette_tsv"); lf.add_argument("trial_tsv")
    e = sp.add_parser("blend-env"); e.add_argument("--used", required=True); e.add_argument("--new", required=True)
    e.add_argument("--alpha", type=float, required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "max-iters":
        print(MAX_ITERS)
    elif a.cmd == "patience":
        print(int(os.environ.get("AC_PATIENCE", PATIENCE)))
    elif a.cmd == "cap":
        print(iteration_cap(a.source))
    elif a.cmd == "select":
        print(select(rows_of(a.tsv), noise()).tag)
    elif a.cmd == "noise":
        print(noise())
    elif a.cmd == "next":
        pat = a.patience if a.patience is not None else int(os.environ.get("AC_PATIENCE", PATIENCE))
        rows = rows_of(a.tsv)
        eff = effective_cap(rows, a.cap, a.promise, noise())
        if eff != a.cap and len(rows) == 1:
            print(f"warm start missed its promise: cal1 {rows[0].overall:.4f} < {a.promise:.4f} - noise -> "
                  f"iteration cap {a.cap} -> {eff}", file=sys.stderr)
        elif eff != a.cap and effective_cap(rows[:-1], a.cap, a.promise, noise()) == a.cap:
            print(f"warm start improved beyond noise while the best still fails the gate -> iteration cap {a.cap} -> {eff}",
                  file=sys.stderr)
        print(*next_step(rows, a.cap, pat, noise(), a.promise))
    elif a.cmd == "blend":
        print(*blend_knobs(a.parent.split(), a.prop.split(), [float(v) for v in a.eff.split()], a.alpha))
    elif a.cmd == "shape":
        best = next(r for r in rows_of(a.tsv) if r.tag == a.best_tag)
        win = choose_shape(best, rows_of(a.shape_tsv)[0], noise())
        print(win.shape, win.tag)
    elif a.cmd == "leadfit":
        pal = rows_of(a.palette_tsv)[0]
        win = choose_lead_fit(pal, rows_of(a.trial_tsv)[0], noise())
        print("keep" if win.tag != pal.tag else "palette", win.tag)
    elif a.cmd == "blend-env":
        new = json.loads(Path(a.new).read_text())
        used = json.loads(Path(a.used).read_text()) if a.used != "-" and Path(a.used).is_file() else None
        Path(a.out).write_text(json.dumps(blend_env(used, new, a.alpha), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
