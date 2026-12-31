#!/usr/bin/env python3
"""Per-bar effect state of the original's stems, and the lead/chord low-pass that follows it.

The generator wrote one static ``.lpf`` per voice for the whole piece, so a filter closed for a verse or opened for a
drop never reached it. Per bar (one bar = one cycle of the song's grid) this measures, on each stem:

  * ``cutoff_hz`` - the frequency below which 99 % of the bar's power lies (occupied bandwidth) over its sounding
    frames; None for a silent bar. ``noise_oct`` is how far the two halves of one bar differ (median, octaves): a bar
    has to differ from the typical bar by more than twice that to count as a change.
  * ``tail_t60_s`` - [bar, seconds] of every free decay (a fall of 25 dB with no new onset), extrapolated to 60 dB.
  * ``onset_autocorr`` - onset-envelope autocorrelation at beat divisions. In a sequenced track it cannot tell an echo
    from a played repeat.

Only the melodic cutoff is played (lead and chords). The bass and drum cutoffs follow which notes and hits sound, and
tails / autocorrelation are recorded only: too few free decays for a per-bar reverb, no way to separate a delay.

Rule (``lpf_bars``): the calibrated static low-pass belongs to the typical (median) bar. A bar whose stem bandwidth is
wider beyond the noise gets ``static x bar / median`` (the calibrator's ``--lead-lpf`` scales that part). Closing
(``close``): a run of ``CLOSE_MIN_BARS`` or more bars darker than BOTH the typical bar and the static filter beyond the
noise plays at the stem's own bandwidth. Every other bar keeps the static value; nothing moves -> None and the piece is
written as before. Following the stem down proportionally (``static x bar / median``) was measured and rejected: it
closed bars the original still has content in (all four references lost up to 0.004, brightness up to 0.08).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

VERSION = 1
SR = 44100
N_FFT = 2048
HOP = 512
OCCUPIED = 0.99             # ITU occupied bandwidth: all but 1 % (-20 dB) of the bar's power lies below the cutoff
ACTIVE_ENERGY = 1e-3        # a frame sounds when its power is within 30 dB of the stem's loud (p95) frames
MIN_ACTIVE = 0.25           # a (half-)bar is measured when at least this fraction of its frames sound
NOISE_SIGMAS = 2.0
CLOSE_MIN_BARS = 4          # a filter closing is a move of an arrangement block (section_map merges shorter ones)
MAX_HZ = 20000              # top of the scored range (compare_audio.FREQ_BANDS high)
TAIL_DB = 25.0              # fall needed to read a free decay (T25)
TAIL_MIN_S = 0.3
DIVISIONS = {"1/16": 0.25, "1/8": 0.5, "3/16": 0.75, "1/4": 1.0, "3/8": 1.5, "1/2": 2.0}   # label -> beats
STEMS = ("melodic", "bass", "drums")


def _stem_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cutoffs(y: np.ndarray, sr: int, bpm: float, nbars: int) -> tuple[list, float]:
    import librosa
    power = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    t = librosa.frames_to_time(np.arange(power.shape[1]), sr=sr, hop_length=HOP)
    energy = power.sum(0)
    sounding = energy > np.percentile(energy, 95) * ACTIVE_ENERGY
    bar_s = 240.0 / bpm

    def cut(t0: float, t1: float) -> float | None:
        span = (t >= t0) & (t < t1)
        m = span & sounding
        if not m.any() or m.sum() < MIN_ACTIVE * (t1 - t0) * sr / HOP:
            return None
        c = np.cumsum(power[:, m].sum(1))
        return float(max(freqs[1], freqs[min(np.searchsorted(c, OCCUPIED * c[-1]), len(freqs) - 1)]))

    bars, halves = [], []
    for b in range(nbars):
        bars.append(cut(b * bar_s, (b + 1) * bar_s))
        h1, h2 = cut(b * bar_s, (b + 0.5) * bar_s), cut((b + 0.5) * bar_s, (b + 1) * bar_s)
        if h1 and h2:
            halves.append(abs(math.log2(h1 / h2)))
    known = [c for c in bars if c]
    # at least one FFT bin at the typical cutoff: two equal halves do not make the measurement exact
    floor = math.log2(1.0 + (sr / N_FFT) / float(np.median(known))) if known else 0.0
    return bars, max(float(np.median(halves)) if halves else 0.0, floor)


def _tails(y: np.ndarray, sr: int, bpm: float) -> list[list[float]]:
    import librosa
    hop = 256
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0] + 1e-6)
    loud = np.percentile(db, 95) - 20.0
    min_n = int(TAIL_MIN_S * sr / hop)
    out, i = [], 0
    while i < len(db) - min_n:
        if db[i] <= loud:
            i += 1
            continue
        j = i
        while j + 1 < len(db) and db[j + 1] <= db[j] + 1.0:
            j += 1
        if j - i >= min_n and db[i] - db[j] >= TAIL_DB:
            seg = db[i:j + 1]
            k = np.where((seg <= seg[0] - 5.0) & (seg >= seg[0] - TAIL_DB))[0]
            if len(k) > 8:
                slope = float(np.polyfit(k * hop / sr, seg[k], 1)[0])
                if slope < 0:
                    out.append([int(i * hop / sr * bpm / 240.0), round(-60.0 / slope, 3)])
            i = j + 1
            continue
        i += 1
    return out


def _autocorr(y: np.ndarray, sr: int, bpm: float) -> dict[str, float]:
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    env = env - env.mean()
    norm = float(np.dot(env, env))
    out = {}
    for name, beats in DIVISIONS.items():
        lag = beats * 60.0 / bpm * sr / HOP
        lo = int(lag)
        vals = [float(np.dot(env[:-n], env[n:]) / norm) for n in (lo, lo + 1) if 0 < n < len(env) and norm > 0]
        out[name] = round(max(vals), 3) if vals else 0.0
    return out


def measure_stem(path: Path, bpm: float, nbars: int) -> dict:
    import librosa
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    bars, noise = _cutoffs(y, sr, bpm, nbars)
    return {"cutoff_hz": [round(c, 1) if c else None for c in bars], "noise_oct": round(noise, 4),
            "tail_t60_s": _tails(y, sr, bpm), "onset_autocorr": _autocorr(y, sr, bpm)}


def measure(stems_dir: Path, bpm: float, nbars: int, cache: Path | None = None) -> dict:
    """{stem: measurement} of every stem present in ``stems_dir``; a stem is re-measured only when its wav, the bpm, the
    bar count or this analysis changed."""
    old = {}
    if cache and cache.exists():
        try:
            old = json.loads(cache.read_text())
        except (OSError, ValueError):
            old = {}
    out = {}
    for name in STEMS:
        wav = stems_dir / f"{name}.wav"
        if not wav.exists():
            continue
        key = {"version": VERSION, "sha1": _stem_hash(wav), "bpm": round(float(bpm), 4), "bars": nbars}
        prev = old.get(name)
        out[name] = prev if prev and prev.get("key") == key else {"key": key, **measure_stem(wav, bpm, nbars)}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}")     # parallel generator runs share this file
        tmp.write_text(json.dumps(out))
        os.replace(tmp, cache)
    return out


def lpf_bars(state: dict, static_hz: float, *, close: bool = False) -> list[int] | None:
    """One low-pass cutoff per bar; None when every bar keeps ``static_hz``. ``close``: see the module docstring."""
    raw = state["cutoff_hz"]
    # 3-bar median: one odd bar (a riser, a cymbal bleeding in) is not a filter move
    smooth = [float(np.median([c for c in raw[max(0, i - 1):i + 2] if c])) if c else None for i, c in enumerate(raw)]
    known = [c for c in smooth if c]
    if not known:
        return None
    ref = float(np.median(known))
    static = int(round(static_hz))
    margin = NOISE_SIGMAS * state["noise_oct"]
    out = []
    for c in smooth:
        value = static
        if c and math.log2(c / ref) > margin:
            value = int(round(min(static * c / ref, max(static, MAX_HZ))))
        out.append(value)
    if close:
        # darker than the piece's typical bar AND than the calibrated filter: the original has nothing up there
        dark = [bool(c) and math.log2(ref / c) > margin and math.log2(static / c) > margin for c in smooth]
        i = 0
        while i < len(dark):
            j = i
            while j < len(dark) and dark[j]:
                j += 1
            if j - i >= CLOSE_MIN_BARS:
                out[i:j] = [int(round(c)) for c in smooth[i:j]]
            i = max(j, i + 1)
    return None if all(v == static for v in out) else out


def pattern(bars: list[int]) -> str:
    return f'.lpf("<{" ".join(str(v) for v in bars)}>")'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stems-dir", type=Path, required=True)
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--bars", type=int, required=True)
    ap.add_argument("--out", type=Path, default=None, help="JSON cache / output (default: print)")
    args = ap.parse_args()
    state = measure(args.stems_dir, args.bpm, args.bars, args.out)
    if not args.out:
        print(json.dumps(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
