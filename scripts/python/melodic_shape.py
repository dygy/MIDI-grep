#!/usr/bin/env python3
"""The melodic voices' (lead + chords) NOTE SHAPE, measured from the melodic stem.

The transcription is quantised to a 16th grid and ``sustain`` fills every step a note sounds on, so the written lead
is a retrigger stream: on Regime CLT 1062 of 1126 consecutive written notes are one step apart, against 226 real
stem onsets (80 % of written onsets have no stem onset; VAGABUNDO 61 %). The stem plays a note and lets it ring.
Here the stem decides, per written trigger:

1. ATTACK  a trigger is kept only if a strong onset of the stem lands on it (``StemEvidence.claim_attacks``: the
           re-attack threshold is Otsu over the stem's own onset strengths, the claim tolerance is half a grid step).
2. HOLD    a kept note lasts until the next attack, the stem going quiet (the envelope decayed to the stem's own
           typical between-note trough) or the bar end; written ``c4@3`` (mini-notation elongation).
3. CHORDS  follow the LEAD's attacks (the stem has one onset stream; the harmony sounds with the note that attacks):
           a chord is kept on a step the lead attacks, and ends at the next lead attack.

4. RE-STRIKE a pitch struck again in its own band while the stem as a whole shows no onset (``pitch_reattacks``).

5. LEGATO a pitch the transcription changes INSIDE a hold, with no stem onset, is kept when the stem's chroma sounds
           the new pitch classes more than the ones now sounding (``chroma_support``; a flicker the stem does not
           play is dropped). It is written as its own array (``leadLegato`` / ``chordsLegato``), entered at the loop
           of the same instrument with a one-step fade-in and no new attack; the struck note ends where it starts.
           Measured on the held steps of the 1-step stream: the stem's chroma favoured the dropped pitch 71 % of the
           time on Regime CLT, 68 % on VAGABUNDO.

No constant here is per-track: thresholds come from :class:`bass_shape.StemEvidence`, lengths from the grid.
Tokens are opaque (``c4``, ``[c3,e3]``), so the same planner shapes both voices. Pure functions, unit-testable
without audio.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from bass_shape import StemEvidence, otsu

# The lead / chord lines play each written note for this fraction of its written length (Strudel ``.clip``) unless the
# calibrator measured the voices' articulation (``--lead-clip``, calibrate_dynamic.py / melodic_solo.py). It is the
# pre-2026-11-15 constant ("a little past the step, a smoother contour"), kept as the start so every earlier piece
# renders byte for byte.
LEAD_CLIP_DEFAULT = 1.3

BAND_LO, BAND_N = 24, 84          # MIDI c1 .. b7: the semitone bands ``pitch_reattacks`` reads
BAND_NEIGHBOURS = 3               # semitones each side a tone must stand above (a minor third)


@dataclass
class Event:
    step: int          # global 16th-step index
    token: str         # ``c4`` or ``[c3,e3]``


def load_evidence(stem_path, *, strong_only: bool = False) -> StemEvidence:
    """The melodic stem's evidence. A polyphonic stem's soft notes are real notes (the weak onset class of the
    bass' Otsu split is the bass' ripple, not the melody's), so by default EVERY onset the detector finds counts as
    an attack; ``strong_only`` restores the bass rule (Otsu over the stem's own onset strengths)."""
    import librosa
    ev = StemEvidence.load(stem_path)
    if not strong_only:
        ev.attacks = ev.onsets
        ev.peak_attacks = ev.peak_onsets
    y, _ = librosa.load(str(stem_path), sr=ev.SR, mono=True)
    hop = ev.HOP * 2
    ev.chroma = librosa.feature.chroma_cqt(y=y, sr=ev.SR, hop_length=hop, bins_per_octave=36)
    ev.chroma_hop_s = hop / ev.SR
    # level (dB) of each semitone's own band over time, on the chroma's clock (``pitch_reattacks``)
    ev.band_db = 20 * np.log10(np.abs(librosa.cqt(y, sr=ev.SR, hop_length=hop, fmin=float(librosa.midi_to_hz(BAND_LO)),
                                                  n_bins=BAND_N, filter_scale=0.5)) + 1e-6)
    return ev


def _rows(token: str, n_rows: int) -> list[int]:
    """Band rows of a note or chord token's pitches that the band table holds."""
    rows = [(int(o) + 1) * 12 + _NAMES.index(n) - BAND_LO for n, o in re.findall(r"([a-g]s?)(-?\d+)", token)]
    return [r for r in rows if 0 <= r < n_rows]


def prominence(ev: StemEvidence, token: str, step: int, step_dur: float) -> float:
    """dB by which the token's loudest pitch band stands above the median of its neighbouring semitones during the
    step: a tone is high, broadband bleed (voice, drums) is near zero."""
    band, hop_s = ev.band_db, ev.chroma_hop_s
    a = max(0, int(round(step * step_dur / hop_s)))
    seg = band[:, a:max(a + 1, int(round((step + 1) * step_dur / hop_s)))]
    if not seg.size:
        return 0.0
    v, best = seg.max(axis=1), 0.0
    for r in _rows(token, len(v)):
        near = [v[j] for j in range(r - BAND_NEIGHBOURS, r + BAND_NEIGHBOURS + 1) if 0 <= j < len(v) and j != r]
        best = max(best, float(v[r] - np.median(near)))
    return best


def pitch_reattacks(events: list[Event], ev: StemEvidence, step_dur: float,
                    struck: set[tuple[int, int]] | None) -> set[int]:
    """The steps whose written pitch is struck again in ITS OWN band. The stem's onset detector reads the whole
    spectrum, so a riff re-striking one pitch under louder material (SOLTEIRA: a 16th-note D6 figure under vocal
    bleed) has no onset there and was written as a few long held notes - the riff's rhythm was gone. A step counts
    when all three hold: the transcriber starts a note of that pitch class on it (``struck``: (step, pitch class)),
    the band is a tone there (``prominence``), and the band rises from its lowest point around the step's start.
    "Tone" and "rises" are both at or above the Otsu split of that measure over all the track's written triggers: a
    fixed 6 dB rise passed 66-90 % of ALL written triggers (the splits are 13-24 dB), and the false strikes took the
    melodic stem's onset F1 down. Without ``struck`` or band evidence: nothing."""
    band = getattr(ev, "band_db", None)
    if band is None or not struck or not events:
        return set()
    hop_s = ev.chroma_hop_s

    def rise(step: int, r: int) -> float:
        """dB from the band's lowest point around the step's start to its highest level after that point."""
        a, m, b, c = (max(0, int(round((step + k) * step_dur / hop_s))) for k in (-0.75, -0.25, 0.25, 0.75))
        pre = band[r, a:b + 1]
        if not pre.size or not band[r, m:c + 1].size:
            return 0.0
        lo = int(np.argmin(pre))
        return float(band[r, a + lo:c + 1].max() - pre[lo])

    tonal = [prominence(ev, e.token, e.step, step_dur) for e in events]
    rises = [{r: rise(e.step, r) for r in _rows(e.token, len(band))} for e in events]
    cut = otsu(np.asarray(tonal))
    rise_cut = otsu(np.asarray([max(x.values()) for x in rises if x]))
    if rise_cut is None:                          # nothing tells a strike from a hold
        return set()
    return {e.step for e, pr, x in zip(events, tonal, rises)
            if (cut is None or pr >= cut)
            and any(v >= rise_cut and (e.step, (r + BAND_LO) % 12) in struck for r, v in x.items())}


def silent_after(ev: StemEvidence, t: float, horizon_s: float) -> float:
    """When the stem next drops below its own sounding level (Otsu over its frames' log RMS) after the attack at
    ``t``, capped at the horizon. A polyphonic stem's notes overlap and ring into each other, so unlike the bass
    (``end_after``: the envelope decaying to the typical between-note trough) a melodic note lasts until the stem
    itself is quiet or the next attack."""
    f0 = int(t / ev.hop_s)
    f1 = min(len(ev.rms), f0 + int(horizon_s / ev.hop_s) + 1)
    seg = ev.rms[f0:f1]
    if seg.size < 3:
        return t
    below = np.nonzero(seg[2:] < ev.level)[0]
    return (f0 + 2 + int(below[0])) * ev.hop_s if below.size else f1 * ev.hop_s


def parse_events(bars: list[str], quantize: int = 16) -> list[Event]:
    """Every non-rest token of the 1-step-per-slot bars as an Event at its global step (an ``@n`` hold advances n)."""
    out: list[Event] = []
    for b, bar in enumerate(bars):
        slot = 0
        for tok in bar.split():
            n = 1
            if "@" in tok:
                tok, _, k = tok.partition("@")
                n = max(1, int(k))
            if tok != "~":
                out.append(Event(b * quantize + slot, tok))
            slot += n
    return out


def attack_steps(events: list[Event], ev: StemEvidence, step_dur: float) -> set[int]:
    """The steps whose written trigger carries an audible stem attack (each strong stem onset is claimed by the ONE
    trigger nearest to it within half a step). A stem with no strong onsets claims every trigger."""
    flags = ev.claim_attacks([e.step * step_dur for e in events], step_dur / 2, peak=True)
    return {e.step for e, f in zip(events, flags) if f}


_NAMES = ["c", "cs", "d", "ds", "e", "f", "fs", "g", "gs", "a", "as", "b"]


def token_midi(token: str) -> int | None:
    """MIDI pitch of a single-note token (``cs4``); None for a chord or an unreadable token."""
    m = re.fullmatch(r"([a-g]s?)(-?\d+)", token)
    return None if not m else (int(m.group(2)) + 1) * 12 + _NAMES.index(m.group(1))


def midi_token(p: int) -> str:
    return f"{_NAMES[p % 12]}{p // 12 - 1}"


def quiet_floor(rms: np.ndarray, level: float) -> float:
    """RMS above which the stem is still SOUNDING, below its global sounding level (Otsu over the whole stem splits
    loud from quiet-but-sounding): the same Otsu split over the frames below the level separates the quiet-but-sounding
    cluster from silence."""
    low = np.asarray(rms, dtype=float)
    low = low[low < level]
    thr = otsu(np.log(low + 1e-9)) if low.size > 2 else None
    return level if thr is None else min(level, float(np.exp(thr)))


def missed_attacks(events: list[Event], ev: StemEvidence, step_dur: float, total_steps: int) -> list[Event]:
    """Strong stem attacks the transcription missed. The written line is built from the transcription's notes at the
    stem's onsets; where the stem re-attacks and no trigger is within half a step (``unclaimed_attacks``; 15 % of
    VAGABUNDO's melodic attacks), the attack is written on the step nearest to it (a step already holding a trigger
    is never doubled). Pitch: the line's previous pitch while the stem's chroma over the next two steps still sounds
    its class (in the strong class set of the 12 values, split by Otsu), else the chroma's strongest class; the
    octave nearest the previous pitch, inside the span the line itself uses. A stem without chroma writes nothing."""
    chroma = getattr(ev, "chroma", None)
    singles = sorted((e for e in events if token_midi(e.token) is not None), key=lambda e: e.step)
    if chroma is None or not singles:
        return []
    lo, hi = min(token_midi(e.token) for e in singles), max(token_midi(e.token) for e in singles)
    taken = {e.step for e in events}
    floor = quiet_floor(ev.rms, ev.level)
    out: list[Event] = []
    for a in ev.unclaimed_attacks([e.step * step_dur for e in events], step_dur / 2):
        step = int(round(a / step_dur))
        if step in taken or not 0 <= step < total_steps:
            continue
        r0, n = int(a / ev.hop_s), max(1, int(step_dur / ev.hop_s))
        later = ev.rms[r0 + n:r0 + 2 * n]
        if later.size == 0 or float(later.max()) < floor:
            continue                                  # nothing still sounds a step later: a click, not a note
        f0 = int(a / ev.chroma_hop_s)
        seg = chroma[:, f0:max(f0 + 1, int((a + 2 * step_dur) / ev.chroma_hop_s))]
        if seg.size == 0:
            continue
        v = seg.mean(axis=0) if seg.ndim == 1 else seg.mean(axis=1)
        prev = [token_midi(e.token) for e in singles if e.step < step] + [token_midi(e.token) for e in out
                                                                          if e.step < step]
        ref = prev[-1] if prev else None
        thr = otsu(v)
        pc = int(np.argmax(v))
        if ref is not None and thr is not None and v[ref % 12] >= thr:
            pc = ref % 12
        cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
        if not cands:
            continue
        pitch = min(cands, key=lambda m: abs(m - ref)) if ref is not None else cands[len(cands) // 2]
        out.append(Event(step, midi_token(pitch)))
        taken.add(step)
    return out


def _format(held: dict[int, tuple[str, int]], nbars: int, quantize: int) -> list[str]:
    """Written bars of ``{step: (token, length)}``: ``c4@3`` for a hold, ``~`` for the gaps."""
    bars = []
    for b in range(nbars):
        toks, s = [], 0
        while s < quantize:
            h = held.get(b * quantize + s)
            if h is None:
                toks.append("~")
                s += 1
            else:
                tok, ln = h
                toks.append(tok if ln == 1 else f"{tok}@{ln}")
                s += ln
        bars.append(" ".join(toks))
    return bars


_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def pitch_classes(token: str) -> list[int]:
    """Pitch classes of a note token (``cs4``, ``[c3,e3]``); an unreadable token has none."""
    out = []
    for name, sharp in re.findall(r"([a-g])(s?)-?\d+", token):
        out.append((_PC[name] + (1 if sharp else 0)) % 12)
    return out


def chroma_support(ev: StemEvidence, token: str, t0: float, t1: float) -> float | None:
    """How strongly the stem sounds ``token``'s pitch classes between ``t0`` and ``t1`` (mean chroma energy,
    normalised by the frame total); None without chroma evidence."""
    chroma = getattr(ev, "chroma", None)
    pcs = pitch_classes(token)
    if chroma is None or not pcs:
        return None
    f0 = int(t0 / ev.chroma_hop_s)
    f1 = max(f0 + 1, int(t1 / ev.chroma_hop_s))
    seg = chroma[:, f0:f1]
    if seg.size == 0:
        return None
    tot = seg.sum(axis=0) + 1e-9
    return float(np.mean(seg[pcs].sum(axis=0) / tot))


def pitch_changes(events: list[Event], start: int, end: int, token: str, ev: StemEvidence,
                  step_dur: float) -> list[Event]:
    """The transcription's pitch changes strictly inside the hold ``(start, end)`` of ``token`` that the stem's
    chroma confirms: a run of events with another token is a change when the stem sounds the run's pitch classes
    more strongly than the ones now sounding. The stem has no new attack there (legato / slide), so these are
    written as legato notes -- the same instrument entered without its attack. A run the chroma does not support
    is a transcription flicker and is left out."""
    inside = [e for e in events if start < e.step < end]
    runs: list[list[Event]] = []
    for e in inside:
        if runs and runs[-1][0].token == e.token:
            runs[-1].append(e)
        else:
            runs.append([e])
    out, cur = [], token
    for i, run in enumerate(runs):
        if run[0].token == cur:
            continue
        stop = runs[i + 1][0].step if i + 1 < len(runs) else end
        t0, t1 = run[0].step * step_dur, stop * step_dur
        new, old = chroma_support(ev, run[0].token, t0, t1), chroma_support(ev, cur, t0, t1)
        if new is not None and old is not None and new > old:
            out.append(run[0])
            cur = run[0].token
    return out


def shape_voice(events: list[Event], keep: set[int], bounds: set[int], ev: StemEvidence, step_dur: float,
                nbars: int, quantize: int = 16, legato: bool = True) -> tuple[list[str], dict]:
    """Written bars of the events at ``keep`` steps, each held until the earliest of: the next step in ``bounds``,
    the stem going quiet, the bar end. A pitch change the transcription makes inside a hold ends the struck note
    there and continues as a legato note (``info["legato_bars"]``: same pitch stream, no new attack). Returns
    (bars, info)."""
    total = nbars * quantize
    bar_dur = step_dur * quantize
    kept = sorted((e for e in events if e.step in keep), key=lambda e: e.step)
    bset = sorted(bounds | {e.step for e in kept})
    held: dict[int, tuple[str, int]] = {}
    soft: dict[int, tuple[str, int]] = {}
    for e in kept:
        nxt = next((s for s in bset if s > e.step), total)
        bar_end = (e.step // quantize + 1) * quantize
        quiet = int(round((silent_after(ev, e.step * step_dur, bar_dur) - e.step * step_dur) / step_dur))
        end = e.step + max(1, min(quiet, nxt - e.step, bar_end - e.step))
        ch = pitch_changes(events, e.step, end, e.token, ev, step_dur) if legato else []
        cuts = [c.step for c in ch] + [end]
        held[e.step] = (e.token, cuts[0] - e.step)
        for c, nx in zip(ch, cuts[1:]):
            soft[c.step] = (c.token, nx - c.step)
    lens = [ln for _, ln in held.values()]
    info = {"triggers_in": len(events), "notes": len(held), "legato_notes": len(soft),
            "legato_bars": _format(soft, nbars, quantize) if soft else None,
            "median_len_steps": float(sorted(lens)[len(lens) // 2]) if lens else 0.0}
    return _format(held, nbars, quantize), info


def shape_melodic(lead_bars: list[str], chord_bars: list[str] | None, bpm: float, ev: StemEvidence,
                  quantize: int = 16, struck: set[tuple[int, int]] | None = None
                  ) -> tuple[list[str], list[str] | None, dict]:
    """Lead (and chord) 1-step bars -> bars that retrigger only on stem attacks and hold between them."""
    nbars = len(lead_bars)
    step_dur = 60.0 / bpm * 4 / quantize
    lead_ev = parse_events(lead_bars, quantize)
    att = attack_steps(lead_ev, ev, step_dur)
    restruck = pitch_reattacks(lead_ev, ev, step_dur, struck) - att
    att |= restruck
    added = missed_attacks(lead_ev, ev, step_dur, nbars * quantize)
    lead_ev = sorted(lead_ev + added, key=lambda e: e.step)
    att = att | {e.step for e in added}
    if not att:                                   # nothing claimed -> leave the voice as transcribed
        return lead_bars, chord_bars, {"lead": None, "chords": None}
    lead_out, lead_info = shape_voice(lead_ev, att, att, ev, step_dur, nbars, quantize)
    chord_out, chord_info = None, None
    if chord_bars:
        chord_out, chord_info = shape_voice(parse_events(chord_bars, quantize), att, att, ev, step_dur, nbars,
                                            quantize)
    return lead_out, chord_out, {"lead": lead_info, "chords": chord_info, "attacks": len(att), "attacks_added": len(added),
                                 "pitch_reattacks": len(restruck),
                                 "stem_attacks": int(len(ev.attacks))}
