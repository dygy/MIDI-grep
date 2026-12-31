#!/usr/bin/env python3
"""Synth-mode timbre measured from the stem, note by note.

The generator knows every note it writes (pitch and time), so the stem can be asked what THAT note sounds like:
the level of harmonic k of the written fundamental (median over notes, the level between harmonics subtracted), and the
broadband noise next to the harmonics. ``tone_js`` writes it as a stock oscillator plus sines on the low harmonics - not
``.partials([..])``: the owner's player (superdough 1.2.5) has no custom waveform. A note the transcription wrote an octave low shows up as
even harmonics only, i.e. the layers then sound the stem's octave.

Nothing here is a chosen sound: harmonics, noise and levels come from the stem. Audio is measured, never replayed.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from lead_synth import FAMILIES, N_HARM, pick_family

NOTE_NAMES = ["c", "cs", "d", "ds", "e", "f", "fs", "g", "gs", "a", "as", "b"]
# Analysis settings (resolution of the measurement, not of the sound)
MAX_PARTIALS = 32          # harmonics measured
SINES = 3                  # low harmonics set one by one (a sine voice each; the live player caps at 128 voices)
LAYER_FLOOR_DB = -30.0     # a harmonic this far under the strongest is not worth a voice
FLOOR_DB = -40.0           # a partial this far under the loudest one is not written
CENTS = 0.029              # search half-width around k*f0 as a frequency ratio (half a semitone)
TOP_HZ = 16000.0
MIN_PERIODS = 8            # a shorter window cannot separate neighbouring harmonics
MIN_NOTES = 8              # fewer measured notes than this is not a profile


def midi_of(name: str, octave: str) -> int:
    return (int(octave) + 1) * 12 + NOTE_NAMES.index(name)


def note_windows(bars: list[str] | None, bpm: float, offset: float = 0.0) -> list[tuple[float, float, int]]:
    """(start s, end s, midi) of every note written in ``bars`` (``c4``, ``c4@3``, ``[c4,e4]@2``, ``~``)."""
    out: list[tuple[float, float, int]] = []
    bar_s = 240.0 / bpm
    for i, bar in enumerate(bars or []):
        toks = [(m.group(1), int(m.group(2) or 1)) for m in re.finditer(r"(\[[^\]]*\]|[^\s@\[\]]+)(?:@(\d+))?", bar)]
        total = sum(w for _, w in toks)
        at = 0
        for tok, w in toks:
            a = offset + bar_s * (i + at / total)
            at += w
            for name, octave in re.findall(r"([a-g]s?)(-?\d+)", tok):
                out.append((a, a + bar_s * w / total, midi_of(name, octave)))
    return out


def _hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _note_amps(seg: np.ndarray, sr: int, f0: float, kmax: int) -> np.ndarray | None:
    """Amplitude of harmonics 1..kmax of ``f0`` in one note, inter-harmonic level removed (power subtraction)."""
    if len(seg) * f0 / sr < MIN_PERIODS:
        return None
    n_fft = 1 << int(np.ceil(np.log2(max(len(seg), sr // 2))))
    win = np.hanning(len(seg))
    mag = np.abs(np.fft.rfft(seg * win, n_fft)) / win.sum()
    hz_bin = sr / n_fft
    main_lobe = 2 * sr / len(seg)          # Hann half main lobe: a peak cannot be located finer than this

    def band(centre: float, half: float) -> np.ndarray:
        lo = max(int((centre - half) / hz_bin), 0)
        hi = min(int(np.ceil((centre + half) / hz_bin)) + 1, len(mag))
        return mag[lo:hi]

    amps = np.zeros(kmax)
    noise = _noise_power(mag, hz_bin, win, f0)
    for k in range(1, kmax + 1):
        f = k * f0
        if f >= min(TOP_HZ, sr / 2 * 0.95):
            break
        half = min(max(f * CENTS, main_lobe / 2), f0 / 2)
        peak = band(f, half).max(initial=0.0)
        between = [band((k + d) * f0, f0 * 0.1) for d in (-0.5, 0.5)]
        floor = float(np.median(np.concatenate(between))) if main_lobe < f0 / 2 else 0.0
        amps[k - 1] = np.sqrt(max(peak ** 2 - floor ** 2, 0.0))
    return amps, noise


def _noise_power(mag: np.ndarray, hz_bin: float, win: np.ndarray, f0: float) -> float:
    """Broadband (not tonal) power of the note: per octave from f0 up, the MEDIAN bin power (harmonics and other
    tonal content are peaks, the median steps over them) over the whole octave."""
    density = mag ** 2 * win.sum() ** 2 / np.sum(win ** 2)      # |FFT|^2 / sum(w^2)
    n_fft = 2 * (len(mag) - 1)
    total, lo = 0.0, f0
    while lo < TOP_HZ:
        a, b = int(lo / hz_bin), min(int(min(2 * lo, TOP_HZ) / hz_bin), len(mag))
        if b > a:
            total += float(np.median(density[a:b])) * (b - a) * 2 / n_fft / np.log(2)    # median -> mean of noise
        lo *= 2
    return total


def partials_of(y: np.ndarray, sr: int, windows: list[tuple[float, float, int]]) -> dict | None:
    """Harmonic profile of the written notes: median over notes of each harmonic's share of the note's power,
    as amplitudes relative to the strongest. Quiet notes (under the median note level: rests, bleed) are skipped."""
    rows, levels, noises = [], [], []
    for a, b, midi in windows:
        seg = y[int(a * sr):int(b * sr)]
        got = _note_amps(seg, sr, _hz(midi), MAX_PARTIALS) if len(seg) else None
        if got is None:
            continue
        amps, noise = got
        power = float(np.sum(amps ** 2))
        if power <= 0:
            continue
        rows.append(amps ** 2 / power)
        levels.append(power)
        noises.append(noise / (2 * power))       # a harmonic bin holds half its sine's amplitude: power = 2*amp^2
    if len(rows) < MIN_NOTES:
        return None
    keep = np.asarray(levels) >= np.median(levels)
    share = np.median(np.asarray(rows)[keep], axis=0)
    if share.max() <= 0:
        return None
    amps = np.sqrt(share / share.max())
    audible = np.where(amps >= 10 ** (FLOOR_DB / 20))[0]
    amps = amps[:audible[-1] + 1]
    return {"partials": [round(float(a), 3) if a >= 10 ** (FLOOR_DB / 20) else 0 for a in amps],
            "noise_ratio": round(float(np.median(np.asarray(noises)[keep])), 4), "notes": int(keep.sum())}


def measure(stem: Path, bars: list[list[str] | None], bpm: float, offset: float = 0.0) -> dict | None:
    """Partials and noise share of the notes written in ``bars`` (one list of bars per voice) as the stem plays them."""
    if not Path(stem).is_file():
        return None
    import librosa
    windows = [w for voice in bars for w in note_windows(voice, bpm, offset)]
    if not windows:
        return None
    y, sr = librosa.load(str(stem), sr=None, mono=True, duration=max(b for _, b, _ in windows) + 0.1)
    return partials_of(y, sr, windows)


def _series(name: str) -> np.ndarray:
    """Signed harmonics of an engine oscillator as Web Audio plays it: its Fourier series, peak-normalised."""
    k = np.arange(1, MAX_PARTIALS * 4 + 1)
    amps = np.asarray([FAMILIES[name](int(i)) for i in k])
    if name == "sawtooth":
        amps *= (-1.0) ** (k + 1)
    if name == "triangle":
        amps *= (-1.0) ** ((k - 1) // 2)
    t = np.arange(4096) / 4096
    return amps / np.abs(amps @ np.sin(2 * np.pi * np.outer(k, t))).max()


def voices(partials: list[float]) -> list[tuple[str, int, float]]:
    """``(oscillator, harmonic, velocity)`` layers that play the measured profile with few voices: ONE stock oscillator
    (the family nearest to the profile) at the level that carries the power above harmonic ``SINES``, plus one sine for
    each of the first ``SINES`` harmonics with the difference to the measured level. Scaled so that the profile peaks
    at 1 like every stock oscillator (the voice's gain keeps its meaning)."""
    amps = np.zeros(MAX_PARTIALS)
    amps[:len(partials)] = partials[:MAX_PARTIALS]
    t = np.arange(4096) / 4096
    amps /= np.abs(amps @ np.sin(2 * np.pi * np.outer(np.arange(1, MAX_PARTIALS + 1), t))).max()
    family, _ = pick_family(amps[:N_HARM] / max(amps[0], 1e-9))
    series = _series(family)[:MAX_PARTIALS]
    upper = np.arange(MAX_PARTIALS) >= SINES
    carried = upper & (series != 0)
    level = float(np.sqrt(np.sum(amps[carried] ** 2) / np.sum(series[carried] ** 2)))
    out = [(family, 1, round(level, 3))] if level >= 0.005 else []
    have = level if out else 0.0
    for i in range(SINES):
        # the sine adds to the carrier's harmonic i+1; either sign of the sum sounds the same: take the one a
        # smallest non-negative level reaches. "Non-negative" up to rounding: where the carrier already plays the harmonic
        # one sign comes out at 0 +- 1 ulp, and on another CPU's -1e-17 the other sign (a whole extra sine) was taken
        tol = 1e-9 * max(float(amps.max()), 1e-12)
        need = max(0.0, min((v for v in (amps[i] - have * series[i], -amps[i] - have * series[i]) if v >= -tol),
                            default=0.0))
        if need >= amps.max() * 10 ** (LAYER_FLOOR_DB / 20):
            out.append(("sine", i + 1, round(float(need), 3)))
    return out


def played_power(layers: list[tuple[str, int, float]]) -> np.ndarray:
    """Amplitude of harmonics 1..MAX_PARTIALS the layers sound together."""
    total = np.zeros(MAX_PARTIALS)
    for name, k, v in layers:
        if name == "sine":
            total[k - 1] += v
        else:
            total += v * _series(name)[:MAX_PARTIALS]
    return np.abs(total)


def _pink_rms() -> float:
    """RMS of the engine's pink noise (superdough noise.mjs: Paul Kellet's filter of white noise in [-1, 1])."""
    from scipy.signal import lfilter
    white = np.random.default_rng(0).uniform(-1, 1, 1 << 18)
    poles = ((0.99886, 0.0555179), (0.99332, 0.0750759), (0.969, 0.153852),
             (0.8665, 0.3104856), (0.55, 0.5329522), (-0.7616, -0.016898))
    pink = sum(lfilter([g], [1, -p], white) for p, g in poles) + white * 0.5362
    pink[1:] += white[:-1] * 0.115926
    return float(np.sqrt(np.mean((pink * 0.11) ** 2)))


def _noise_layer(layers: list[tuple[str, int, float]]) -> int:
    """The layer the noise rides on: the loudest one (its velocity scales the noise, so it has the most headroom)."""
    return max(range(len(layers)), key=lambda i: layers[i][2])


def noise_control(spec: dict) -> float:
    """``.noise(x)`` of the loudest layer that reproduces the stem's noise-to-harmonics power ratio. The engine mixes
    pink noise at gain 2x (x <= 0.5) into that layer's unit oscillator, and the layer's velocity scales both."""
    layers = voices(spec["partials"])
    voice_rms = float(np.sqrt(np.sum(played_power(layers) ** 2) / 2))
    x = float(np.sqrt(spec.get("noise_ratio", 0.0))) * voice_rms / (2 * _pink_rms() * layers[_noise_layer(layers)][2])
    return round(min(x, 0.5), 3)


def tone_js(name: str, spec: dict) -> list[str]:
    """``const <name>Tone``: the measured timbre as plain Strudel every engine version plays - a stock oscillator plus
    sines on the low harmonics of the written note (``add(note(..))``), levels as ``velocity`` (multiplies the voice's
    ``.gain``)."""
    layers = voices(spec["partials"])
    noise = noise_control(spec)
    breath = f".noise(i === {_noise_layer(layers)} ? {noise:g} : 0)" if noise > 0 else ""
    rows = ", ".join(f"['{s}', {k}, {v:g}]" for s, k, v in layers)
    return [f"// {name} tone measured on the stem ({spec['notes']} notes): [oscillator, harmonic of the written note, level]"
            + (", plus the stem's noise share on the loudest." if noise > 0 else "."),
            "// Edit a level, add or drop a layer.",
            f"const {name}Voices = [{rows}]",
            f"const {name}Tone = p => stack(...{name}Voices.map(([s, k, a], i) => "
            f"p.add(note(12 * Math.log2(k))).s(s).velocity(a){breath}))"]
