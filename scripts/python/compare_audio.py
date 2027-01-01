#!/usr/bin/env python3
"""
Compare rendered audio with original stems.
Analyzes spectral, rhythmic, and timbral differences.
"""

import argparse
import json
import os
import numpy as np
import librosa
from scipy.signal import find_peaks
import librosa.display
import sys
from scipy import signal
from scipy.spatial.distance import cosine

import compare_reuse   # provenance of an analysis + --reuse-from (issue #14)
import compare_cache   # on-disk cache of the reference side (original / --control); MIDIGREP_COMPARE_CACHE=0 bypasses

# Global flag for quiet mode (suppress status messages to stdout)
_QUIET_MODE = False

# ── Spec 003 editability stamping ─────────────────────────────────────────────────────────
# When `--strudel PATH` is given, the replay detector (editability_check.py) runs BEFORE any
# audio is loaded. A failing deliverable is never scored: a short-circuit JSON is written and
# the process exits 3. A passing one gets `to_json_fields()` merged into the top level of the
# results dict at every write site (stdout JSON, comparison.json, stem_comparison.json, -o).
# Without `--strudel` nothing changes (no new keys). Metric math is untouched.
EXIT_EDITABILITY_FAIL = 3
_EDITABILITY_STAMP = None  # dict from editability_check.to_json_fields(), or None


def run_editability_check(strudel_path):
    """Run the spec-003 replay detector on a Strudel file and return its JSON fields.

    Returns the five `to_json_fields()` keys (editability / generation_mode /
    editability_violations / editable_voice_count / texture_voice_count). A parse error or an
    unreadable file is reported fail-closed as `editability: "fail"` with the reason in
    `editability_violations` — an unverifiable deliverable must not be scored either.
    """
    from editability_check import check_editability, to_json_fields, ParseError
    try:
        with open(strudel_path, encoding='utf-8') as f:
            code = f.read()
    except OSError as e:
        return {
            "editability": "fail",
            "generation_mode": None,
            "editability_violations": [f"cannot read strudel file {strudel_path}: {e}"],
            "editable_voice_count": 0,
            "texture_voice_count": 0,
        }
    try:
        return to_json_fields(check_editability(code))
    except ParseError as e:
        return {
            "editability": "fail",
            "generation_mode": None,
            "editability_violations": [f"parse error: {e}"],
            "editable_voice_count": 0,
            "texture_voice_count": 0,
        }


def stamp_editability(results):
    """Merge the editability fields (if a --strudel check ran) into a results dict (in place)."""
    if results is not None and _EDITABILITY_STAMP:
        results.update(_EDITABILITY_STAMP)
    return results


def editability_fail_payload(fields):
    """The short-circuit JSON written when the detector fails: no `comparison`, no score."""
    return {
        "editability": "fail",
        "generation_mode": fields.get("generation_mode"),
        "editability_violations": list(fields.get("editability_violations", [])),
        "editable_voice_count": fields.get("editable_voice_count", 0),
        "texture_voice_count": fields.get("texture_voice_count", 0),
        "comparison": None,
    }

def log(msg):
    """Print message to stderr in quiet mode, stdout otherwise."""
    if _QUIET_MODE:
        print(msg, file=sys.stderr)
    else:
        print(msg)

# 1 LSB of a 16-bit file, the format renders are written in: a frame whose RMS is within it cannot be told from
# digital silence by the format, and is made digital silence before anything measures it.
PCM16_LSB = 1.0 / 32768


def gate_format_silence(y, frame=2048, hop=512):
    """Zero every sample covered by a centred analysis frame (librosa's default size) whose RMS <= PCM16_LSB.
    Dither or rounding residue then measures exactly as the digital silence it sounds like."""
    if y is None or len(y) == 0:
        return y
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    centres = np.flatnonzero(rms <= PCM16_LSB) * hop
    edges = np.zeros(len(y) + 1, dtype=np.int64)
    np.add.at(edges, np.clip(centres - frame // 2, 0, len(y)), 1)
    np.add.at(edges, np.clip(centres + frame // 2, 0, len(y)), -1)
    return np.where(np.cumsum(edges[:-1]) > 0, 0, y).astype(y.dtype)


def load_audio(path, sr=22050, duration=None):
    """Load audio file and return mono signal."""
    try:
        y, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
        return gate_format_silence(y)
    except Exception as e:
        print(f"Error loading {path}: {e}", file=sys.stderr)
        return None

def rms_normalize(y, target_rms=0.1):
    """Scale a signal to a target global RMS.

    A mastered commercial track sits far louder (RMS ~0.22) than raw Strudel/BlackHole
    output (RMS ~0.07). Comparing absolute levels unfairly penalises the render for
    mastering loudness rather than musical content. Normalising both signals to a common
    loudness makes the spectral/timbre/energy comparison level-independent; the energy
    metric then measures the *dynamic envelope* (where the track gets louder/quieter),
    which still honestly reflects real differences like sparse, gappy arrangements.
    """
    if y is None or len(y) == 0:
        return y
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms < 1e-9:
        return y
    return y * (target_rms / rms)

def correct_octave_error(tempo, prior_center=120, prior_range=40):
    """
    Correct tempo octave errors by picking the candidate closest to expected range.
    Synthesized audio often has dense transients that confuse beat trackers.
    """
    if tempo <= 0:
        return 120.0

    # Generate octave candidates
    candidates = [
        tempo,
        tempo / 2,
        tempo * 2,
        tempo * 2 / 3,  # 3:2 ratio (e.g., 215 -> 143)
        tempo * 3 / 2,
    ]

    # Filter to reasonable range (70-180 BPM for most music)
    valid = [t for t in candidates if 70 <= t <= 180]
    if not valid:
        valid = candidates  # Fallback to all if none in range

    # Pick closest to prior center (typically 120 BPM)
    return min(valid, key=lambda t: abs(t - prior_center))

# Check tempo at various musical ratios (including non-standard ones for synthesized audio): synthesized audio often
# triggers the beat tracker at faster rates due to transients
TEMPO_RATIOS = [1.0, 2.0, 0.5, 3.0, 1/3, 4.0, 0.25, 1.5, 0.67, 1.6, 0.625]


def tempo_match(orig_tempo, rend_tempo, orig_raw=None, rend_raw=None):
    """(BPM difference at the corrected original's scale, ratio) of the best musical match between two tempos.

    correct_octave_error maps each file's tempo toward 120 on its own and may pick a different factor for each:
    BibiBabydoll "Melhor Sobrar" (2026-11-15): the original's beat tracker read 152, the render's 76 (the same pulse an
    octave down), corrected to 101.3 (x2/3) and 114 (x3/2) - a ratio of 8/9, in no list: tempo similarity 0.167 at the
    right tempo. So the RAW reads are compared too and the closer match counts (it can only raise a similarity)."""
    pairs = [(orig_tempo, rend_tempo)]
    if orig_raw and rend_raw:
        pairs.append((float(orig_raw), float(rend_raw)))
    best, best_ratio = float('inf'), 1.0
    for o_t, r_t in pairs:
        scale = orig_tempo / o_t      # a raw diff in BPM is expressed at the corrected original's scale
        for ratio in TEMPO_RATIOS:
            diff = abs(o_t - r_t * ratio) * scale
            if diff < best:
                best, best_ratio = diff, ratio
    return best, best_ratio


def compute_spectral_features(y, sr=22050):
    """Compute spectral features for comparison."""
    features = {}

    # Spectral centroid (brightness)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features['centroid_mean'] = float(np.mean(centroid))
    features['centroid_std'] = float(np.std(centroid))

    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features['bandwidth_mean'] = float(np.mean(bandwidth))

    # Spectral rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features['rolloff_mean'] = float(np.mean(rolloff))

    # Spectral flatness (noise vs tonal)
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    features['flatness_mean'] = float(np.mean(flatness))

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features['zcr_mean'] = float(np.mean(zcr))

    # RMS energy
    rms = librosa.feature.rms(y=y)[0]
    features['rms_mean'] = float(np.mean(rms))
    features['rms_std'] = float(np.std(rms))

    return features

def compute_mfcc_features(y, sr=22050, n_mfcc=13):
    """Compute MFCC features for timbral comparison."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc, axis=1)

def compute_chroma_features(y, sr=22050):
    """Compute chroma features for harmonic comparison."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    return np.mean(chroma, axis=1)

def _ac_support(onset_env, bpm, sr, hop_length=512):
    """Normalized autocorrelation support of an onset envelope for a candidate tempo.

    Mean of the (zero-lag-normalized) autocorrelation at the first four multiples of the beat
    period, each taken as the max within +-3% of the lag. Higher = the envelope really repeats
    at that tempo. Comparable across envelopes because of the zero-lag normalization.
    """
    if bpm <= 0 or onset_env is None or len(onset_env) < 8:
        return 0.0
    env = onset_env - np.mean(onset_env)
    denom = float(np.sum(env ** 2))
    if denom < 1e-12:
        return 0.0
    ac = np.correlate(env, env, mode='full')[len(env) - 1:] / denom
    period = 60.0 / bpm * sr / hop_length  # frames per beat
    vals = []
    for k in range(1, 5):
        lo = int(np.floor(period * k * 0.97))
        hi = int(np.ceil(period * k * 1.03))
        if hi >= len(ac):
            break
        vals.append(float(np.max(ac[max(lo, 1):hi + 1])))
    return float(np.mean(vals)) if vals else 0.0


def _low_band_onset_env(y, sr, lo=30.0, hi=200.0, hop_length=256, n_fft=4096):
    """Kick-region onset envelope: positive log-magnitude flux summed over STFT bins in lo-hi Hz.

    Deliberately NOT onset_strength on a band-passed signal: that runs through a 128-bin mel
    filterbank where most bins are empty below 200 Hz, and the default mean aggregation is
    dominated by filter leakage from dense mid/high content.
    """
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    f = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    m = (f >= lo) & (f <= hi)
    L = np.log1p(100.0 * S[m])
    return np.maximum(0.0, np.diff(L, axis=1, prepend=L[:, :1])).sum(axis=0)


def estimate_tempo(y, sr=22050, prior_bpm=None, hop_length=512):
    """Robust tempo estimate with two candidates and a support-based pick.

    A: full-band `librosa.beat.beat_track` (the original estimator, octave-corrected).
    B: low-band (30-200 Hz) onset envelope + `librosa.feature.tempo`, with `prior_bpm` used ONLY
       as librosa's `start_bpm` prior (a weak log-normal prior, never an override).
    The candidate whose own onset envelope has the stronger autocorrelation support wins; on a
    near-tie (<0.02) the full-band candidate is kept so previously-correct reads don't change.
    Returns (tempo, info) where info = {candidates, tempo_method}.
    """
    # Candidate A (existing estimator)
    tempo_a, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    if hasattr(tempo_a, '__len__'):
        tempo_a = tempo_a[0] if len(tempo_a) > 0 else 120.0
    raw_a = float(tempo_a)
    tempo_a = correct_octave_error(raw_a)
    env_a = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    cands = [{'method': 'full_band_beat_track', 'bpm': float(tempo_a), 'raw_bpm': raw_a,
              'support': _ac_support(env_a, tempo_a, sr, hop_length)}]

    # Candidate B (low-band kick envelope)
    try:
        hop_b = hop_length // 2  # finer lag resolution for the kick candidate
        env_b = _low_band_onset_env(y, sr, hop_length=hop_b)
        start = float(prior_bpm) if prior_bpm and prior_bpm > 0 else 120.0
        tb = librosa.feature.tempo(onset_envelope=env_b, sr=sr, hop_length=hop_b,
                                   start_bpm=start, max_tempo=200)
        raw_b = float(np.atleast_1d(tb)[0])
        tempo_b = correct_octave_error(raw_b)
        cands.append({'method': 'low_band_tempo', 'bpm': float(tempo_b), 'raw_bpm': raw_b,
                      'support': _ac_support(env_b, tempo_b, sr, hop_b)})
    except Exception as e:  # never let the tempo metric crash a comparison
        log(f"Warning: low-band tempo candidate failed: {e}")

    chosen = cands[0]
    if len(cands) > 1 and cands[1]['support'] > cands[0]['support'] + 0.02:
        chosen = cands[1]
    return float(chosen['bpm']), {'tempo_candidates': cands, 'tempo_method': chosen['method'], 'tempo_raw': chosen['raw_bpm'],
                                  'beat_count': len(beats)}


def compute_rhythm_features(y, sr=22050, prior_bpm=None):
    """Compute rhythm/tempo features.

    `prior_bpm` (the other file's tempo) is only a weak start_bpm prior for the low-band
    candidate; see estimate_tempo().
    """
    features = {}

    tempo, info = estimate_tempo(y, sr=sr, prior_bpm=prior_bpm)
    features['tempo'] = float(tempo)
    features['tempo_raw'] = float(info['tempo_raw'])   # before correct_octave_error (see the tempo similarity)
    features['beat_count'] = info['beat_count']
    features['tempo_candidates'] = info['tempo_candidates']
    features['tempo_method'] = info['tempo_method']

    # Onset strength
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    features['onset_strength_mean'] = float(np.mean(onset_env))
    features['onset_strength_std'] = float(np.std(onset_env))

    # Tempogram for rhythm pattern
    tempogram = librosa.feature.tempogram(y=y, sr=sr)
    features['rhythm_regularity'] = float(np.mean(np.max(tempogram, axis=0)))

    return features

# Band table (Hz) behind every `bands` / `band_differences` number. Module level so calibrate_dynamic.py
# derives its band-edge bounds from the same source instead of retyping them.
FREQ_BANDS = {
    'sub_bass': (20, 60),      # Sub bass
    'bass': (60, 250),         # Bass
    'low_mid': (250, 500),     # Low mids
    'mid': (500, 2000),        # Mids
    'high_mid': (2000, 4000),  # High mids
    'high': (4000, 10000),     # Highs
}


def compute_frequency_bands(y, sr=22050):
    """Analyze energy in frequency bands (sub-bass, bass, mids, highs)."""
    # Compute spectrogram
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)

    bands = FREQ_BANDS

    band_energy = {}
    total_energy = np.sum(S ** 2)

    for band_name, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs < high)
        band_energy[band_name] = float(np.sum(S[mask, :] ** 2) / max(total_energy, 1e-10))

    return band_energy

# --- Time-aligned (temporal) similarity -------------------------------------------------
# The static components below (mean MFCC, mean chroma, average band shares, mean centroid) are
# time-averages: two different songs in the same genre score alike. The temporal block asks
# "is this THE song, in time": after aligning the two signals it compares frame-by-frame chroma,
# log-mel and RMS, plus onset-matching F1 (MIREX convention: greedy one-to-one, +/-50 ms).
TEMPORAL_HOP = 512

# The score's composition, module level so diagnose.py ranks a component's cost with the same numbers instead of
# retyping them: overall = STATIC_SHARE x static + (1 - STATIC_SHARE) x temporal; static = sum(STATIC_WEIGHTS x
# component); temporal = mean of TEMPORAL_COMPONENTS. FREQUENCY BALANCE is #1: previous weights hid real problems
# (89% when sub_bass was -41% off).
STATIC_WEIGHTS = {
    'frequency_balance_similarity': 0.40,  # Most important - frequency bands must match
    'mfcc_similarity': 0.20,               # Timbre/texture
    'energy_similarity': 0.15,             # Loudness/dynamics
    'brightness_similarity': 0.15,         # Spectral balance
    'tempo_similarity': 0.05,              # Tempo (usually matches)
    'chroma_similarity': 0.05,             # Pitch/harmony (often inflated)
}
TEMPORAL_COMPONENTS = ('chroma_corr', 'mel_corr', 'onset_f1', 'envelope_corr')
STATIC_SHARE = 0.5
TEMPORAL_ONSET_TOL_S = 0.05   # MIREX onset-evaluation tolerance window (+/-50 ms)
TEMPORAL_N_MELS = 64
# Which frames count in the frame-wise chroma / log-mel correlations, and for how much. A frame silent on both
# sides (`gate_format_silence`) counts for nothing; silent on one side only it scores 0. The weight is the loudness of
# the louder of the two frames in sones, which double per +10 dB (ISO 532): separator residue ~60 dB under a stem's
# playing level is no silence to the format, but weighs ~1/70 of a played frame.
SONE_EXPONENT = 20 * np.log10(2) / 10   # loudness ~ amplitude ** this


def _shifted_pair(a, b, lag):
    """Overlap of two equal-rate sequences for a lag in frames (lag > 0: a's head is dropped)."""
    n = min(a.shape[-1], b.shape[-1])
    if lag >= 0:
        return a[..., lag:n], b[..., :n - lag]
    return a[..., :n + lag], b[..., -lag:n]


# A lag candidate is "tied" with the onset-best one when their score difference is smaller than this many
# standard errors of that difference (block-wise over bars), and a harmony preference must exceed the same
# number of standard errors to overrule the onset evidence. 1 = the usual one-standard-error convention.
ALIGN_TIE_Z = 1.0
ALIGN_MIN_BLOCKS = 3   # fewer bars than this gives no standard error: "cannot separate"


def _separation_z(terms_a, terms_b):
    """z of (sum a - sum b) from per-block score contributions: mean difference over its standard error.
    Fewer than ALIGN_MIN_BLOCKS blocks, or no variance with no difference -> 0.0 (cannot separate)."""
    j = min(len(terms_a), len(terms_b))
    if j < ALIGN_MIN_BLOCKS:
        return 0.0
    d = np.asarray(terms_a[:j]) - np.asarray(terms_b[:j])
    se = float(np.std(d, ddof=1)) * np.sqrt(j)
    tot = float(d.sum())
    if se <= 0:
        return float(np.inf) if tot > 0 else (-float(np.inf) if tot < 0 else 0.0)
    return tot / se


def _pearson_terms(x, y, group):
    """(score, per-group contributions) of the Pearson correlation of x and y (2-D: bins x columns).
    Contributions are the products summed over `group` columns, over the norms: they add up to the score."""
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    d = np.linalg.norm(x) * np.linalg.norm(y)
    if d <= 0:
        return None, []
    prod = (x * y).sum(axis=0)
    g = max(1, int(group))
    k = len(prod) // g
    return float(prod.sum() / d), list(prod[:k * g].reshape(k, g).sum(axis=1) / d)


def _harmony_terms(ca, cb, lag, beat_frames, beats_per_bar):
    """Selection-only score of one lag: Pearson of beat-block-averaged chroma trajectories (per-pitch-class
    mean removed). Coarse and global, unlike the scored per-frame `chroma_corr`, and NOT bar-periodic: it
    changes when the chord progression is shifted by a bar. Returns (score or None, per-bar terms)."""
    x, y = _shifted_pair(ca, cb, lag)
    nb = min(x.shape[1], y.shape[1]) // beat_frames
    if nb < 2:
        return None, []
    x = x[:, :nb * beat_frames].reshape(x.shape[0], nb, beat_frames).mean(axis=2)
    y = y[:, :nb * beat_frames].reshape(y.shape[0], nb, beat_frames).mean(axis=2)
    return _pearson_terms(x, y, beats_per_bar)


def _beats_per_bar(onset_env, beat_frames):
    """3 or 4 beats per bar, whichever the onset envelope's own periodicity supports (mean autocorrelation
    at the first two multiples of the bar); a tie is 4. Measured, not assumed 4/4."""
    best, best_v = 4, -np.inf
    env = onset_env - np.mean(onset_env)
    denom = float(np.sum(env ** 2))
    if denom < 1e-12 or beat_frames < 1:
        return 4
    ac = np.correlate(env, env, mode='full')[len(env) - 1:] / denom
    for m in (4, 3):
        vals = []
        for k in (1, 2):
            lag = int(round(m * k * beat_frames))
            lo, hi = max(1, int(lag * 0.97)), int(np.ceil(lag * 1.03))
            if hi >= len(ac):
                break
            vals.append(float(np.max(ac[lo:hi + 1])))
        v = float(np.mean(vals)) if vals else -np.inf
        if v > best_v:
            best, best_v = m, v
    return best


def _curve_peaks(curve, inside, distance):
    """Indices of true local maxima of `curve` (at least `distance` apart) that lie inside the search window.
    `curve` extends beyond the window, so a window edge where the curve still climbs is not a peak."""
    finite = np.isfinite(curve)
    floor = curve[finite].min() - 1.0
    padded = np.concatenate([[floor], np.where(finite, curve, floor), [floor]])
    peaks, _ = find_peaks(padded, distance=distance)
    return [int(i) - 1 for i in peaks if inside[int(i) - 1] and finite[int(i) - 1]]


def _align_by_onset_envelope(orig, rend, sr, max_lag_s, hop=TEMPORAL_HOP, return_info=False,
                             beat_s=None, chroma=None, beats_per_bar=None, onset_env_orig=None):
    """Align `rend` to `orig`, searching +/- max_lag_s (one bar). Returns (orig_a, rend_a, lag_seconds):
    equal-length views. lag_seconds > 0 means the render's events come EARLIER than the
    original's (the original's head was trimmed); < 0 means the render's head was trimmed.

    The onset-strength cross-correlation is the primary evidence. Looped music repeats every bar, so lag 0
    and +/-1 bar nearly tie and the plain argmax can be a coin flip. Therefore:
      1. Candidates = true local maxima (at least a beat apart) of the curve inside the window. The curve is
         computed one beat beyond the window so a window edge that is still rising is not a peak.
      2. b = the best candidate by onset score. A candidate is TIED with b when its deficit is below
         ALIGN_TIE_Z standard errors (block-wise over bars) or when its lag is b's plus a whole number of bars
         (+/- half a beat): looped music is self-similar under a bar shift, so its onset score there says
         nothing about timing. With no tied candidate b is final.
      3. Among b and its tied candidates the harmony-trajectory score (`_harmony_terms`, not bar-periodic, a
         different feature from the scored components) may overrule b, but only if it separates the winner
         from b by more than ALIGN_TIE_Z standard errors of its own; otherwise b stays.
    onset_env_orig: the precomputed onset envelope of `orig` (same call, same hop).
    beat_s: beat length (default max_lag_s/4); chroma: optional precomputed (chroma_orig, chroma_rend)
    on the same hop. return_info=True appends the candidate dicts (chosen first) for comparison.json."""
    ea = onset_env_orig if onset_env_orig is not None else librosa.onset.onset_strength(y=orig, sr=sr, hop_length=hop)
    eb = librosa.onset.onset_strength(y=rend, sr=sr, hop_length=hop)
    n = min(len(ea), len(eb))
    ea = ea[:n] - ea[:n].mean()
    eb = eb[:n] - eb[:n].mean()
    beat_s = beat_s if beat_s and beat_s > 0 else max_lag_s / 4
    beat_frames = max(1, int(round(beat_s * sr / hop)))
    max_lag = int(min(max(max_lag_s, 0.0) * sr / hop, n // 2))
    ext = int(min(max_lag + beat_frames, n // 2))
    lags = np.arange(-ext, ext + 1)
    curve = np.full(len(lags), -np.inf)
    for i, lag in enumerate(lags):
        x, y = _shifted_pair(ea, eb, int(lag))
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        curve[i] = float(np.dot(x, y) / denom) if denom > 0 else -np.inf
    inside = np.abs(lags) <= max_lag
    finite = np.isfinite(curve)
    if not (finite & inside).any():
        m = min(len(orig), len(rend))
        out = (orig[:m], rend[:m], 0.0)
        return (*out, []) if return_info else out
    cand = _curve_peaks(curve, inside, beat_frames)
    if not cand:   # a monotone curve inside the window: its in-window maximum is all there is
        cand = [int(np.argmax(np.where(inside & finite, curve, -np.inf)))]
    cand.sort(key=lambda i: -curve[i])
    bi = cand[0]                                             # onset best (true local maximum)
    bpb = beats_per_bar or max(1, int(round(max_lag_s / beat_s)))
    bar_frames = max(1, bpb * beat_frames)

    def onset_terms(i):
        x, y = _shifted_pair(ea, eb, int(lags[i]))
        d = np.linalg.norm(x) * np.linalg.norm(y)
        k = len(x) // bar_frames
        return list((x * y)[:k * bar_frames].reshape(k, bar_frames).sum(axis=1) / d) if d > 0 else []

    t_best = onset_terms(bi)
    z_on = {i: _separation_z(t_best, onset_terms(i)) for i in cand[1:]}
    def bar_alias(i):
        """lag differs from the onset best by a whole number of bars (+/- half a beat, the same resolution
        at which neighbouring peaks are merged): onset timing cannot tell these apart, whatever its score."""
        d = (lags[i] - lags[bi]) / bar_frames
        return abs(d) >= 0.5 and abs(d - round(d)) * bar_frames < beat_frames / 2

    tied = [bi] + [i for i in cand[1:] if z_on[i] < ALIGN_TIE_Z or bar_alias(i)]
    if chroma is None and len(tied) > 1:
        chroma = (librosa.feature.chroma_cqt(y=orig, sr=sr, hop_length=hop),
                  librosa.feature.chroma_cqt(y=rend, sr=sr, hop_length=hop))
    harm = {}
    if chroma is not None and len(cand) > 1:
        for i in cand:
            harm[i] = _harmony_terms(chroma[0], chroma[1], int(lags[i]), beat_frames, bpb)
    chosen, decided_by = bi, 'onset'
    if len(tied) > 1:
        scored = [i for i in tied if harm.get(i, (None, []))[0] is not None]
        if scored:
            hi = max(scored, key=lambda i: harm[i][0])
            if hi != bi and bi in scored and _separation_z(harm[hi][1], harm[bi][1]) > ALIGN_TIE_Z:
                chosen, decided_by = hi, 'harmony'
    listed = list(dict.fromkeys([chosen, bi] + tied + cand[:2]))
    infos = []
    for i in listed:
        h = harm.get(i, (None, []))[0]
        infos.append({'lag_seconds': float(lags[i] * hop / sr),
                      'onset_score': float(curve[i]) if np.isfinite(curve[i]) else None,
                      'harmony_score': float(h) if h is not None and np.isfinite(h) else None,
                      'onset_tied': bool(i in tied),
                      'chosen': bool(i == chosen)})
    infos[0]['decided_by'] = decided_by
    best_lag = int(lags[chosen])
    shift = best_lag * hop
    if shift >= 0:
        orig, rend = orig[shift:], rend
    else:
        orig, rend = orig, rend[-shift:]
    m = min(len(orig), len(rend))
    out = (orig[:m], rend[:m], float(best_lag * hop / sr))
    return (*out, infos) if return_info else out


def _empty_temporal(**extra):
    """The temporal block's full key set at zero: the empty-render and alignment-failure fallbacks."""
    return {'lag_seconds': 0.0, 'lag_candidates': [], 'chroma_corr': 0.0, 'mel_corr': 0.0,
            'onset_f1': 0.0, 'envelope_corr': 0.0, 'temporal_similarity': 0.0, **extra}


def _slice_chroma(chroma, lag_frames, n_samples, hop):
    """The precomputed full-signal chroma pair cut to the span of the aligned signals (a lag of whole
    hops is a whole-frame shift, so this equals recomputing on the aligned audio up to edge padding)."""
    x, y = _shifted_pair(chroma[0], chroma[1], lag_frames)
    k = 1 + n_samples // hop
    return x[:, :k], y[:, :k]


def _framewise_corr_per_frame(A, B):
    """Pearson correlation across feature bins for each frame of A and B (bins x frames); 0 where either
    side is flat across bins (no shape to share)."""
    n = min(A.shape[1], B.shape[1])
    A = A[:, :n] - A[:, :n].mean(axis=0)
    B = B[:, :n] - B[:, :n].mean(axis=0)
    na = np.linalg.norm(A, axis=0)
    nb = np.linalg.norm(B, axis=0)
    shaped = (na > 0) & (nb > 0)
    corr = np.zeros(n)
    corr[shaped] = (A[:, shaped] * B[:, shaped]).sum(axis=0) / (na[shaped] * nb[shaped])
    return corr


def _weighted_mean(values, weights):
    total = float(np.sum(weights))
    return float(np.sum(values * weights) / total) if total > 0 else 0.0


def _pearson(x, y):
    n = min(len(x), len(y))
    x, y = x[:n] - np.mean(x[:n]), y[:n] - np.mean(y[:n])
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denom) if denom > 0 else 0.0


def onset_f_measure(ref, est, tol=TEMPORAL_ONSET_TOL_S):
    """Onset F1 with greedy one-to-one matching within +/- tol seconds (MIREX convention)."""
    ref = np.sort(np.asarray(ref, dtype=float))
    est = np.sort(np.asarray(est, dtype=float))
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    used = np.zeros(len(est), dtype=bool)
    hits = 0
    for r in ref:
        d = np.abs(est - r)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            hits += 1
    if hits == 0:
        return 0.0
    p, rc = hits / len(est), hits / len(ref)
    return float(2 * p * rc / (p + rc))


def compute_temporal_frames(orig, rend, sr=22050, hop=TEMPORAL_HOP, chroma=None):
    """Frame-level arrays on ALIGNED equal-length signals (as `load_audio` gates them), reusable for whole-file
    and per-window scoring: per-frame chroma/mel Pearson and their shared weight, both RMS envelopes, and both
    onset time lists."""
    if chroma is not None:   # precomputed by the aligner and sliced to the aligned span
        ca, cb = chroma
    else:
        ca = librosa.feature.chroma_cqt(y=orig, sr=sr, hop_length=hop)
        cb = librosa.feature.chroma_cqt(y=rend, sr=sr, hop_length=hop)
    ma = librosa.power_to_db(librosa.feature.melspectrogram(y=orig, sr=sr, hop_length=hop, n_mels=TEMPORAL_N_MELS))
    mb = librosa.power_to_db(librosa.feature.melspectrogram(y=rend, sr=sr, hop_length=hop, n_mels=TEMPORAL_N_MELS))
    env_o = librosa.feature.rms(y=orig, hop_length=hop)[0]
    env_r = librosa.feature.rms(y=rend, hop_length=hop)[0]
    chroma_c, mel_c = _framewise_corr_per_frame(ca, cb), _framewise_corr_per_frame(ma, mb)
    n = min(len(chroma_c), len(mel_c), len(env_o), len(env_r))
    plays_o, plays_r = env_o[:n] > 0, env_r[:n] > 0
    loudness = np.maximum(env_o[:n], env_r[:n]).astype(float) ** SONE_EXPONENT   # 0 when both are silent
    return {
        'chroma_c': np.where(plays_o & plays_r, chroma_c[:n], 0.0),
        'mel_c': np.where(plays_o & plays_r, mel_c[:n], 0.0),
        'weight': loudness,
        'env_o': env_o, 'env_r': env_r,
        'on_o': librosa.onset.onset_detect(y=orig, sr=sr, hop_length=hop, units='time'),
        'on_r': librosa.onset.onset_detect(y=rend, sr=sr, hop_length=hop, units='time'),
        'sr': sr, 'hop': hop,
    }


def temporal_components(fr, t0=None, t1=None):
    """The four temporal components (each clamped to [0,1]) plus their mean, over the whole
    aligned signal or the [t0, t1) seconds slice of the frame arrays."""
    sr, hop = fr['sr'], fr['hop']
    if t0 is None:
        f0, f1 = 0, None
        on_o, on_r = fr['on_o'], fr['on_r']
    else:
        f0, f1 = int(t0 * sr / hop), int(t1 * sr / hop)
        on_o = fr['on_o'][(fr['on_o'] >= t0) & (fr['on_o'] < t1)]
        on_r = fr['on_r'][(fr['on_r'] >= t0) & (fr['on_r'] < t1)]
    sl = slice(f0, f1)
    comps = {   # keys = TEMPORAL_COMPONENTS
        'chroma_corr': _weighted_mean(fr['chroma_c'][sl], fr['weight'][sl]),
        'mel_corr': _weighted_mean(fr['mel_c'][sl], fr['weight'][sl]),
        'onset_f1': onset_f_measure(on_o, on_r),
        'envelope_corr': _pearson(fr['env_o'][sl], fr['env_r'][sl]),
    }
    comps = {k: float(min(1.0, max(0.0, v))) if np.isfinite(v) else 0.0 for k, v in comps.items()}
    comps['temporal_similarity'] = float(np.mean(list(comps.values())))
    return comps


def _control_result(original_path, control_path, duration, synth_config_path, orig_sha):
    """compare_audio(original, control): a pure function of the two files, the duration, the synth config and the
    feature code, and the same for every render of a track - cached whole on disk."""
    def compute():
        return compare_audio(original_path, control_path, duration, synth_config_path=synth_config_path)
    if not orig_sha or not compare_cache.enabled():
        return compute()
    try:
        ctrl_sha = compare_cache.file_digest(control_path)
        cfg = None
        if synth_config_path:
            with open(synth_config_path, 'r') as f:
                cfg = json.load(f)
            cfg = {'tolerance': cfg.get('tempo', {}).get('tempo_tolerance'), 'bpm': cfg.get('tempo', {}).get('tempo_bpm')}
    except Exception:
        return compute()   # unreadable control / config: compute() reports it exactly as before
    return compare_cache.get_or_compute(
        {'kind': 'control-pair', 'orig': orig_sha, 'control': ctrl_sha, 'sr': 22050, 'duration': duration,
         'synth_tempo': cfg, 'target_rms': 0.1, 'n_mfcc': 13, 'hop': TEMPORAL_HOP, 'bands': FREQ_BANDS}, compute)


def compare_audio(original_path, rendered_path, duration=60, synth_config_path=None, control_path=None):
    """Compare original and rendered audio files.

    Args:
        original_path: Path to original audio
        rendered_path: Path to rendered audio
        duration: Max duration to analyze
        synth_config_path: Optional path to synth_config.json for AI-derived tolerance
        control_path: Optional audio of a DIFFERENT song (same genre). It is scored against the
            same original with this same function (no further control) and recorded as
            comparison.chance / comparison.margin_over_chance: the render must beat it.
    """
    # Load AI-derived config for tempo tolerance AND expected BPM
    ai_tempo_tolerance = None
    expected_bpm = None  # Known BPM from original analysis - use instead of re-detecting
    if synth_config_path:
        try:
            with open(synth_config_path, 'r') as f:
                synth_config = json.load(f)
            ai_tempo_tolerance = synth_config.get('tempo', {}).get('tempo_tolerance')
            expected_bpm = synth_config.get('tempo', {}).get('tempo_bpm')
            if ai_tempo_tolerance:
                log(f"Using AI-derived tempo tolerance: {ai_tempo_tolerance:.1%}")
            if expected_bpm:
                log(f"Using known BPM from analysis: {expected_bpm:.1f} (skip re-detection on rendered)")
        except Exception as e:
            log(f"Warning: Could not load synth config: {e}")

    log(f"Loading original: {original_path}")
    orig_sha = None
    if compare_cache.enabled():
        try:
            orig_sha = compare_cache.file_digest(original_path)
        except OSError:
            orig_sha = None   # unreadable: load_audio reports it below
    if orig_sha:
        original = compare_cache.get_or_compute(
            {'kind': 'orig-audio', 'sha': orig_sha, 'sr': 22050, 'duration': duration},
            lambda: load_audio(original_path, duration=duration))
    else:
        original = load_audio(original_path, duration=duration)

    log(f"Loading rendered: {rendered_path}")
    rendered = load_audio(rendered_path, duration=duration)

    if original is None or rendered is None:
        return None

    # Guard against an empty/near-silent render (e.g. a Strudel parse error produced 0-length
    # audio). Without this, downstream feature extraction crashes ('can't extend empty axis 0')
    # and takes the whole extract down. Report a zero-similarity result instead so the run
    # continues and the failure is visible.
    MIN_SAMPLES = 22050  # ~1 second at 22.05kHz
    if len(rendered) < MIN_SAMPLES or len(original) < MIN_SAMPLES:
        log(f"Render too short/empty (orig={len(original)}, rend={len(rendered)} samples) — "
            f"reporting zero similarity")
        return {
            'duration_analyzed': len(rendered) / 22050,
            'original': {}, 'rendered': {},
            'comparison': {
                'overall_similarity': 0.0, 'mfcc_similarity': 0.0, 'chroma_similarity': 0.0,
                'energy_similarity': 0.0, 'brightness_similarity': 0.0,
                'frequency_balance_similarity': 0.0, 'tempo_similarity': 0.0,
                'section_aware_similarity': 0.0, 'section_aware_window_count': 0,
                'static_similarity': 0.0,
                'temporal': _empty_temporal(),
                'render_empty': True,
            },
            'insights': ['Rendered audio is empty/too short — likely a Strudel parse or render error.'],
        }

    # Normalize lengths
    min_len = min(len(original), len(rendered))
    original = original[:min_len]
    rendered = rendered[:min_len]

    # Keep raw RMS (for reporting how quiet the render actually is) before loudness-matching.
    raw_orig_rms = float(np.sqrt(np.mean(original ** 2))) if min_len else 0.0
    raw_rend_rms = float(np.sqrt(np.mean(rendered ** 2))) if min_len else 0.0

    # Loudness-normalize both so absolute mastering level doesn't bias the comparison.
    original = rms_normalize(original)
    rendered = rms_normalize(rendered)

    log(f"Analyzing {min_len / 22050:.1f} seconds of audio...")

    results = {
        'duration_analyzed': min_len / 22050,
        'original': {},
        'rendered': {},
        'comparison': {}
    }

    # Reference-side features: a function of the original's content, the analysed span and the feature code only,
    # so they are cached on disk (compare_cache) and the ~45 compares of a track pay for them once.
    def _orig_cached(what, fn):
        if not orig_sha:
            return fn()
        return compare_cache.get_or_compute(
            {'kind': 'orig-' + what, 'sha': orig_sha, 'sr': 22050, 'duration': duration, 'n': int(min_len),
             'target_rms': 0.1, 'n_mfcc': 13, 'hop': TEMPORAL_HOP, 'bands': FREQ_BANDS}, fn)

    def _orig_static():
        return {'spectral': compute_spectral_features(original),
                'mfcc': compute_mfcc_features(original),
                'chroma': compute_chroma_features(original),
                'rhythm': compute_rhythm_features(original),
                'bands': compute_frequency_bands(original),
                'env': librosa.feature.rms(y=original)[0]}

    log("Computing original features (cached on disk)...")
    orig_static = _orig_cached('static', _orig_static)

    # Compute features for both
    log("Computing spectral features...")
    results['original']['spectral'] = orig_static['spectral']
    results['rendered']['spectral'] = compute_spectral_features(rendered)

    log("Computing MFCC features...")
    orig_mfcc = orig_static['mfcc']
    rend_mfcc = compute_mfcc_features(rendered)

    log("Computing chroma features...")
    orig_chroma = orig_static['chroma']
    rend_chroma = compute_chroma_features(rendered)

    log("Computing rhythm features...")
    results['original']['rhythm'] = orig_static['rhythm']
    # Rendered: the original's tempo is only a weak start_bpm prior (never an override).
    results['rendered']['rhythm'] = compute_rhythm_features(
        rendered, prior_bpm=results['original']['rhythm']['tempo'])

    # Use expected BPM for rendered audio if available
    # Synthesized audio confuses beat trackers with dense transients
    # We KNOW the tempo we rendered at - use that for accurate comparison
    if expected_bpm:
        orig_tempo = results['original']['rhythm']['tempo']
        detected_rend_tempo = results['rendered']['rhythm']['tempo']
        log(f"  Original detected: {orig_tempo:.1f} BPM")
        log(f"  Rendered detected: {detected_rend_tempo:.1f} BPM (using known: {expected_bpm:.1f})")
        # Override rendered tempo with known value - this is what we actually rendered
        results['rendered']['rhythm']['tempo'] = expected_bpm
        results['rendered']['rhythm']['tempo_detected'] = detected_rend_tempo  # Keep for debugging

    log("Computing frequency band energy...")
    results['original']['bands'] = orig_static['bands']
    results['rendered']['bands'] = compute_frequency_bands(rendered)

    # Compute similarity scores
    log("Computing similarity scores...")

    # MFCC similarity (timbre) - guard against NaN from zero-norm vectors
    mfcc_sim = 1 - cosine(orig_mfcc, rend_mfcc)
    if np.isnan(mfcc_sim):
        log("  WARNING: MFCC cosine returned NaN (zero-norm vector), defaulting to 0.0")
        mfcc_sim = 0.0
    results['comparison']['mfcc_similarity'] = float(mfcc_sim)

    # Chroma similarity (harmony) - guard against NaN from zero-norm vectors
    chroma_sim = 1 - cosine(orig_chroma, rend_chroma)
    if np.isnan(chroma_sim):
        log("  WARNING: Chroma cosine returned NaN (zero-norm vector), defaulting to 0.0")
        chroma_sim = 0.0
    results['comparison']['chroma_similarity'] = float(chroma_sim)

    # Spectral centroid difference (brightness) - guard against 0/0
    centroid_orig = results['original']['spectral']['centroid_mean']
    centroid_rend = results['rendered']['spectral']['centroid_mean']
    centroid_max = max(centroid_orig, centroid_rend)
    if centroid_max > 0:
        centroid_ratio = min(centroid_orig, centroid_rend) / centroid_max
    else:
        log("  WARNING: Both spectral centroids are 0, defaulting brightness to 0.0")
        centroid_ratio = 0.0
    results['comparison']['brightness_similarity'] = float(centroid_ratio)

    # Tempo similarity with octave handling (half-time/double-time are musically equivalent)
    orig_tempo = results['original']['rhythm']['tempo']
    rend_tempo = results['rendered']['rhythm']['tempo']

    # If we used expected_bpm, tempos should match well
    if expected_bpm:
        # Direct comparison since rendered tempo was set to expected
        best_tempo_diff = abs(orig_tempo - rend_tempo)
        best_ratio = 1.0
    else:
        best_tempo_diff, best_ratio = tempo_match(orig_tempo, rend_tempo,
                                                  results['original']['rhythm'].get('tempo_raw'),
                                                  results['rendered']['rhythm'].get('tempo_raw'))

    # Store the best match info
    results['comparison']['tempo_ratio_used'] = best_ratio
    results['comparison']['tempo_diff_bpm'] = best_tempo_diff
    results['comparison']['tempo_candidates'] = results['rendered']['rhythm'].get('tempo_candidates', [])
    results['comparison']['tempo_method'] = results['rendered']['rhythm'].get('tempo_method')

    # Calculate similarity using AI-derived or default tolerance
    # AI-derived tolerance accounts for beat regularity and tempo estimate variance
    if ai_tempo_tolerance:
        tolerance = orig_tempo * ai_tempo_tolerance  # AI-derived
    else:
        tolerance = orig_tempo * 0.15  # Default 15% if no config
    tempo_sim = max(0, 1 - best_tempo_diff / tolerance)
    results['comparison']['tempo_similarity'] = float(tempo_sim)

    # Energy distribution similarity - USE MEAN ABSOLUTE ERROR, NOT COSINE!
    # Cosine similarity measures angle (shape), not magnitude differences
    # If sub_bass is 25% vs 5% (-20% off), cosine might still give 95%!
    # We need a metric that ACTUALLY penalizes per-band differences
    orig_bands = np.array(list(results['original']['bands'].values()))
    rend_bands = np.array(list(results['rendered']['bands'].values()))

    # Calculate per-band absolute differences
    band_diffs = np.abs(orig_bands - rend_bands)

    # Store per-band differences for debugging
    band_names = list(results['original']['bands'].keys())
    results['comparison']['band_differences'] = {
        band_names[i]: float(band_diffs[i] * 100) for i in range(len(band_names))
    }

    # Mean absolute error - each 1% difference costs 1% similarity
    # Max possible MAE is ~50% (if all energy in one band in orig, different band in rend)
    # Scale to 0-1: 0% MAE = 1.0 similarity, 50% MAE = 0.0 similarity
    mae = np.mean(band_diffs)
    band_sim = max(0.0, 1.0 - mae * 2)  # 50% avg diff = 0% similarity

    # Also calculate max band difference (worst offender)
    max_diff = np.max(band_diffs)
    results['comparison']['worst_band_diff'] = float(max_diff * 100)

    # Penalize severely if ANY band is off by more than 15%
    if max_diff > 0.15:
        penalty = (max_diff - 0.15) * 2  # Each 1% over 15% costs 2%
        band_sim = max(0.0, band_sim - penalty)

    results['comparison']['frequency_balance_similarity'] = float(band_sim)

    # Energy = dynamic-envelope match on the loudness-normalized signals.
    # (Both signals are RMS-matched, so this measures HOW energy moves over time —
    # density, gaps, swells — not absolute loudness, which is a mastering artifact.)
    orig_env = orig_static['env']
    rend_env = librosa.feature.rms(y=rendered)[0]
    n = min(len(orig_env), len(rend_env))
    orig_env, rend_env = orig_env[:n], rend_env[:n]
    # Normalize each envelope to unit mean so we compare shape, then MAE-based similarity.
    oe = orig_env / (orig_env.mean() + 1e-10)
    re = rend_env / (rend_env.mean() + 1e-10)
    env_mae = float(np.mean(np.abs(oe - re)))
    energy_sim = max(0.0, min(1.0, 1.0 - env_mae / 2.0))
    results['comparison']['energy_similarity'] = energy_sim
    # Preserve the raw loudness gap as diagnostic info (not scored).
    results['comparison']['raw_rms_ratio'] = float(
        min(raw_orig_rms, raw_rend_rms) / max(raw_orig_rms, raw_rend_rms, 1e-10)
    )

    # Overall similarity (weighted average)
    # FREQUENCY BALANCE is #1 priority - if bands are off, the audio sounds wrong
    # Previous weights hid real problems (89% when sub_bass was -41% off!)
    weights = STATIC_WEIGHTS

    overall = sum(results['comparison'][k] * w for k, w in weights.items())
    if np.isnan(overall):
        log("  WARNING: Overall similarity is NaN, recalculating with NaN-safe values")
        safe_sum = 0.0
        safe_weight = 0.0
        for k, w in weights.items():
            v = results['comparison'][k]
            if not np.isnan(v):
                safe_sum += v * w
                safe_weight += w
        overall = safe_sum / safe_weight if safe_weight > 0 else 0.0
    static_overall = float(overall)
    results['comparison']['static_similarity'] = static_overall

    # Temporal similarity: align the render to the original (lag of max normalized cross-correlation
    # of onset envelopes, searched within ONE BAR at the original's own tempo), then compare the
    # aligned signals frame by frame. Static = "sounds like this mix"; temporal = "is this song,
    # in time". Equal weight, because the static terms alone cannot tell two songs of one genre apart.
    log("Computing temporal (time-aligned) similarity...")
    temporal_frames = None
    temporal_failed = False
    # The aligned signals feed BOTH halves of every score (whole file and section windows), so the static and
    # temporal halves of a window always cover the same audio. Unaligned fallback only if alignment itself fails.
    orig_a, rend_a = original, rendered
    temporal = _empty_temporal()
    try:
        bpm_o = float(results['original']['rhythm']['tempo'])
        hop = TEMPORAL_HOP
        orig_onset_env = _orig_cached('onset-env', lambda: librosa.onset.onset_strength(y=original, sr=22050, hop_length=hop))
        beat_s, bpb = None, None
        if not np.isfinite(bpm_o) or bpm_o <= 0:
            log("  WARNING: no valid original tempo, aligning with lag 0 only")
            max_lag_s = 0.0
        else:
            beat_s = 60.0 / bpm_o
            bpb = _beats_per_bar(orig_onset_env, beat_s * 22050 / hop)
            max_lag_s = bpb * beat_s   # one bar, beats per bar measured from the onset periodicity
        chroma_full = (_orig_cached('chroma-full', lambda: librosa.feature.chroma_cqt(y=original, sr=22050, hop_length=hop)),
                       librosa.feature.chroma_cqt(y=rendered, sr=22050, hop_length=hop))
        orig_a, rend_a, lag_s, lag_cands = _align_by_onset_envelope(
            original, rendered, 22050, max_lag_s, return_info=True, beat_s=beat_s, chroma=chroma_full,
            beats_per_bar=bpb, onset_env_orig=orig_onset_env)
        chroma_a = _slice_chroma(chroma_full, int(round(lag_s * 22050 / hop)), min(len(orig_a), len(rend_a)), hop)
        temporal_frames = compute_temporal_frames(orig_a, rend_a, chroma=chroma_a)
        temporal = {'lag_seconds': lag_s, 'lag_candidates': lag_cands, **temporal_components(temporal_frames)}
    except Exception as _e:
        # A measurement failure is never silently scored: overall falls back to the static score alone, the
        # failure is written into the result, and eval/gate.py FAILS any comparison carrying temporal_failed.
        log(f"  WARNING: temporal similarity failed ({_e}); overall = static, temporal_failed set")
        temporal_failed = True
        temporal_frames = None
        orig_a, rend_a = original, rendered
        temporal = {**temporal, 'error': f"{type(_e).__name__}: {_e}"}
    results['comparison']['temporal'] = temporal
    if temporal_failed:
        results['comparison']['temporal_failed'] = True
        overall = static_overall
    else:
        overall = STATIC_SHARE * static_overall + (1 - STATIC_SHARE) * temporal['temporal_similarity']
    if np.isnan(overall):
        overall = 0.0
    results['comparison']['overall_similarity'] = float(overall)

    # Section-aware similarity: mean per-window score using fixed 10s windows.
    # A static loop produces windows that all score at ~overall_similarity, so this
    # won't reward it. A track that evolves (louder drop, different chord) will score
    # LOWER here than a well-adapted render, making this an honest evolution signal.
    # Falls back to overall_similarity if windowing fails (guard: short audio, errors).
    results['comparison']['section_windows'] = []
    try:
        _window_size = 10.0  # seconds — long enough for stable MFCC, short enough for structure
        _window_samples = int(_window_size * 22050)
        _aligned_len = min(len(orig_a), len(rend_a))   # shorter than min_len by the lag; the tail is dropped
        if _aligned_len >= _window_samples * 2:
            # Compute per-window similarity directly from the aligned (normalized) arrays
            _windows = _aligned_len // _window_samples
            _win_sims = []
            _win_records = []
            for _wi in range(_windows):
                _ws = _wi * _window_samples
                _we = _ws + _window_samples
                _ow = orig_a[_ws:_we]
                _rw = rend_a[_ws:_we]
                # MFCC + band + energy (same proportions as compare_windowed)
                _omfcc = compute_mfcc_features(_ow)
                _rmfcc = compute_mfcc_features(_rw)
                _omfcc_sum = np.sum(_omfcc)
                _rmfcc_sum = np.sum(_rmfcc)
                if _omfcc_sum == 0 or _rmfcc_sum == 0:
                    _mfcc_w = 0.0
                else:
                    _mfcc_w = float(1 - cosine(_omfcc, _rmfcc))
                    if np.isnan(_mfcc_w):
                        _mfcc_w = 0.0
                _ob_d = compute_frequency_bands(_ow)
                _band_names = list(_ob_d.keys())   # band names come from the in-loop call
                _ob = np.array(list(_ob_d.values()))
                _rb = np.array(list(compute_frequency_bands(_rw).values()))
                _band_diff = {n: float(d) for n, d in zip(_band_names, _rb - _ob)}
                if np.sum(_ob) > 0:
                    _bd = np.abs(_ob - _rb)
                    _band_w = float(max(0.0, 1.0 - np.mean(_bd) * 2))
                    _mx = float(np.max(_bd))
                    if _mx > 0.15:
                        _band_w = max(0.0, _band_w - (_mx - 0.15) * 2)
                else:
                    _band_w = 0.0
                _o_rms = float(np.sqrt(np.mean(_ow ** 2)))
                _r_rms = float(np.sqrt(np.mean(_rw ** 2)))
                _energy_w = float(min(_o_rms, _r_rms) / max(_o_rms, _r_rms, 1e-10))
                _static_win = 0.40 * _mfcc_w + 0.35 * _band_w + 0.25 * _energy_w
                # temporal components for the same window, sliced from the aligned frame arrays
                if temporal_frames is not None:
                    _tw = temporal_components(temporal_frames, _ws / 22050, _we / 22050)
                else:
                    _tw = {'chroma_corr': 0.0, 'mel_corr': 0.0, 'onset_f1': 0.0,
                           'envelope_corr': 0.0, 'temporal_similarity': 0.0}
                _win_sim = _static_win if temporal_failed else STATIC_SHARE * _static_win + (1 - STATIC_SHARE) * _tw['temporal_similarity']
                _win_sims.append(float(_win_sim))
                _win_records.append({
                    't0': float(_ws / 22050), 't1': float(_we / 22050),
                    'mfcc': _mfcc_w, 'band': _band_w, 'energy': _energy_w,
                    'static': float(_static_win),
                    'chroma_corr': _tw['chroma_corr'], 'mel_corr': _tw['mel_corr'],
                    'onset_f1': _tw['onset_f1'], 'envelope_corr': _tw['envelope_corr'],
                    'temporal': _tw['temporal_similarity'],
                    'win': float(_win_sim), 'orig_rms': _o_rms, 'rend_rms': _r_rms,
                    'band_diff': _band_diff,
                    # absolute band shares, so downstream can form orig/rend ratios
                    # (band_diff alone cannot): consumed by calibrate_dynamic.py
                    'orig_bands': {n: float(v) for n, v in zip(_band_names, _ob)},
                    'rend_bands': {n: float(v) for n, v in zip(_band_names, _rb)},
                })
            if _win_sims:
                results['comparison']['section_windows'] = _win_records
                results['comparison']['section_aware_similarity'] = float(np.mean(_win_sims))
                results['comparison']['section_aware_window_count'] = len(_win_sims)
            else:
                results['comparison']['section_aware_similarity'] = float(overall)
                results['comparison']['section_aware_window_count'] = 0
        else:
            # Audio too short for multiple windows — fall back to overall
            results['comparison']['section_aware_similarity'] = float(overall)
            results['comparison']['section_aware_window_count'] = 0
    except Exception as _e:
        log(f"  WARNING: section_aware_similarity computation failed ({_e}), falling back to overall")
        results['comparison']['section_windows'] = []
        results['comparison']['section_aware_similarity'] = float(overall)
        results['comparison']['section_aware_window_count'] = 0

    # Chance control: the same function scores a DIFFERENT song against this original.
    if control_path:
        log(f"Scoring chance control: {control_path}")
        # same function, same synth_config as the render (same tempo handling), no further control
        try:
            ctrl = _control_result(original_path, control_path, duration, synth_config_path, orig_sha)
            cc = (ctrl or {}).get('comparison') or {}
            if not cc or cc.get('render_empty'):
                raise ValueError("control audio could not be scored (empty / unreadable / too short)")
            results['comparison']['chance'] = {
                'path': str(control_path),
                'overall': cc['overall_similarity'],
                'section_aware': cc.get('section_aware_similarity'),
                'temporal': cc['temporal']['temporal_similarity'],
                'lag_seconds': cc['temporal'].get('lag_seconds'),
                'lag_candidates': cc['temporal'].get('lag_candidates'),
                **({'temporal_failed': True} if cc.get('temporal_failed') else {}),
            }
            results['comparison']['margin_over_chance'] = float(
                results['comparison']['overall_similarity'] - cc['overall_similarity'])
        except Exception as _e:  # fail closed: eval/gate.py FAILS a comparison whose chance control errored
            log(f"  WARNING: chance control failed ({_e})")
            results['comparison']['chance'] = {'path': str(control_path), 'error': f"{type(_e).__name__}: {_e}"}

    # Generate insights
    results['insights'] = generate_insights(results)

    return results

def generate_insights(results):
    """Generate human-readable insights from comparison."""
    insights = []
    comp = results['comparison']
    orig = results['original']
    rend = results['rendered']

    overall = comp['overall_similarity'] * 100
    insights.append(f"Overall similarity: {overall:.1f}%")

    # Tempo
    tempo_diff = abs(orig['rhythm']['tempo'] - rend['rhythm']['tempo'])
    if tempo_diff < 2:
        insights.append(f"Tempo: Excellent match ({orig['rhythm']['tempo']:.0f} vs {rend['rhythm']['tempo']:.0f} BPM)")
    elif tempo_diff < 5:
        insights.append(f"Tempo: Good match ({orig['rhythm']['tempo']:.0f} vs {rend['rhythm']['tempo']:.0f} BPM)")
    else:
        insights.append(f"Tempo: Mismatch ({orig['rhythm']['tempo']:.0f} vs {rend['rhythm']['tempo']:.0f} BPM)")

    # Timbre
    mfcc_pct = comp['mfcc_similarity'] * 100
    if mfcc_pct > 80:
        insights.append(f"Timbre: Very similar ({mfcc_pct:.0f}%)")
    elif mfcc_pct > 60:
        insights.append(f"Timbre: Moderately similar ({mfcc_pct:.0f}%)")
    else:
        insights.append(f"Timbre: Different character ({mfcc_pct:.0f}%)")

    # Harmony
    chroma_pct = comp['chroma_similarity'] * 100
    if chroma_pct > 80:
        insights.append(f"Harmony: Strong match ({chroma_pct:.0f}%)")
    elif chroma_pct > 60:
        insights.append(f"Harmony: Partial match ({chroma_pct:.0f}%)")
    else:
        insights.append(f"Harmony: Different key/chords ({chroma_pct:.0f}%)")

    # Temporal (time-aligned)
    t = comp.get('temporal')
    if t:
        insights.append(
            f"Temporal: {t['temporal_similarity']*100:.0f}% (chroma {t['chroma_corr']*100:.0f}%, "
            f"mel {t['mel_corr']*100:.0f}%, onsets F1 {t['onset_f1']*100:.0f}%, "
            f"envelope {t['envelope_corr']*100:.0f}%; lag {t['lag_seconds']:+.3f}s)")
    if 'margin_over_chance' in comp:
        insights.append(f"Margin over a different song: {comp['margin_over_chance']*100:+.1f} points")

    # Frequency balance
    insights.append("")
    insights.append("Frequency balance:")
    for band in ['sub_bass', 'bass', 'mid', 'high']:
        orig_val = orig['bands'].get(band, 0) * 100
        rend_val = rend['bands'].get(band, 0) * 100
        diff = rend_val - orig_val
        direction = "+" if diff > 0 else ""
        insights.append(f"  {band}: orig {orig_val:.1f}% vs rend {rend_val:.1f}% ({direction}{diff:.1f}%)")

    # Suggestions
    insights.append("")
    insights.append("Suggestions to improve similarity:")

    if rend['bands']['bass'] < orig['bands']['bass'] * 0.7:
        insights.append("  - Increase bass presence (add sub-octave, boost LPF cutoff)")
    if rend['bands']['bass'] > orig['bands']['bass'] * 1.5:
        insights.append("  - Reduce bass (lower gain, reduce distortion)")

    if rend['bands']['high'] < orig['bands']['high'] * 0.5:
        insights.append("  - Add more high frequency content (hi-hats, bright synths)")
    if rend['bands']['high'] > orig['bands']['high'] * 2:
        insights.append("  - Reduce highs (lower LPF, reduce hi-hat volume)")

    if comp['chroma_similarity'] < 0.6:
        insights.append("  - Check key detection - harmony doesn't match well")

    if rend['spectral']['rms_mean'] < orig['spectral']['rms_mean'] * 0.5:
        insights.append("  - Rendered output is too quiet - increase overall gain")

    return insights

def print_report(results):
    """Print formatted comparison report."""
    print("\n" + "=" * 60)
    print("AUDIO COMPARISON REPORT")
    print("=" * 60)

    print(f"\nDuration analyzed: {results['duration_analyzed']:.1f} seconds")

    print("\n--- SIMILARITY SCORES ---")
    for key, value in results['comparison'].items():
        # Skip non-numeric values (like band_differences dict)
        if not isinstance(value, (int, float)):
            continue
        label = key.replace('_', ' ').title()
        bar_len = int(max(0, min(1, value)) * 20)  # Clamp to 0-1 range
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"{label:30} [{bar}] {value*100:5.1f}%")

    temporal = results['comparison'].get('temporal')
    if temporal:
        print("\n--- TEMPORAL (time-aligned) ---")
        print(f"{'Lag Seconds':30} {temporal['lag_seconds']:+.3f}")
        for key in ('chroma_corr', 'mel_corr', 'onset_f1', 'envelope_corr', 'temporal_similarity'):
            value = temporal[key]
            bar_len = int(max(0, min(1, value)) * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"{key.replace('_', ' ').title():30} [{bar}] {value*100:5.1f}%")
    chance = results['comparison'].get('chance')
    if chance:
        print(f"\nChance control (different song): overall {chance['overall']*100:.1f}%, "
              f"temporal {chance['temporal']*100:.1f}% -> margin "
              f"{results['comparison']['margin_over_chance']*100:+.1f} points")

    print("\n--- INSIGHTS ---")
    for insight in results['insights']:
        print(insight)

    print("\n--- DETAILED METRICS ---")
    print("\nOriginal audio:")
    print(f"  Tempo: {results['original']['rhythm']['tempo']:.1f} BPM")
    print(f"  Brightness: {results['original']['spectral']['centroid_mean']:.0f} Hz")
    print(f"  RMS Energy: {results['original']['spectral']['rms_mean']:.4f}")

    print("\nRendered audio:")
    print(f"  Tempo: {results['rendered']['rhythm']['tempo']:.1f} BPM")
    print(f"  Brightness: {results['rendered']['spectral']['centroid_mean']:.0f} Hz")
    print(f"  RMS Energy: {results['rendered']['spectral']['rms_mean']:.4f}")

    print("=" * 60)

def setup_chart_style():
    """Setup matplotlib style for dark theme charts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Enhanced dark theme styling
    plt.rcParams['text.color'] = '#c9d1d9'
    plt.rcParams['axes.labelcolor'] = '#c9d1d9'
    plt.rcParams['axes.edgecolor'] = '#30363d'
    plt.rcParams['xtick.color'] = '#8b949e'
    plt.rcParams['ytick.color'] = '#8b949e'
    plt.rcParams['axes.titlecolor'] = '#c9d1d9'
    plt.rcParams['figure.titlesize'] = 14
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['font.family'] = 'sans-serif'

    return plt

def generate_frequency_bands_chart(results, output_path):
    """Generate frequency band distribution chart with enhanced styling."""
    plt = setup_chart_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    bands = ['sub_bass', 'bass', 'low_mid', 'mid', 'high_mid', 'high']
    band_labels = ['Sub Bass\n(20-60Hz)', 'Bass\n(60-250Hz)', 'Low Mid\n(250-500Hz)',
                   'Mid\n(500-2kHz)', 'High Mid\n(2-4kHz)', 'High\n(4-10kHz)']
    x = np.arange(len(bands))
    width = 0.35

    orig_vals = [results['original']['bands'].get(b, 0) * 100 for b in bands]
    rend_vals = [results['rendered']['bands'].get(b, 0) * 100 for b in bands]

    # Use gradient colors for better visual appeal
    bars1 = ax.bar(x - width/2, orig_vals, width, label='Original', color='#58a6ff',
                   alpha=0.85, edgecolor='#79c0ff', linewidth=1)
    bars2 = ax.bar(x + width/2, rend_vals, width, label='Rendered', color='#3fb950',
                   alpha=0.85, edgecolor='#7ee787', linewidth=1)

    # Add value labels on top of bars
    for bar, val in zip(bars1, orig_vals):
        if val > 0.5:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color='#58a6ff')
    for bar, val in zip(bars2, rend_vals):
        if val > 0.5:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color='#3fb950')

    ax.set_ylabel('Energy Distribution (%)', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(band_labels, fontsize=10)
    ax.legend(loc='upper right', facecolor='#21262d', edgecolor='#30363d',
              labelcolor='#c9d1d9', fontsize=11)
    ax.grid(True, alpha=0.15, axis='y', linestyle='--')
    ax.set_axisbelow(True)

    # Add subtle difference indicators
    for i, (o, r) in enumerate(zip(orig_vals, rend_vals)):
        diff = r - o
        if abs(diff) > 2:  # Only show significant differences
            color = '#3fb950' if diff > 0 else '#f85149'
            sign = '+' if diff > 0 else ''
            ax.annotate(f'{sign}{diff:.1f}%', xy=(x[i], max(o, r) + 2),
                       ha='center', fontsize=8, color=color, alpha=0.8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
    plt.close()

def generate_similarity_chart(results, output_path):
    """Generate similarity scores chart with enhanced styling and overall score."""
    plt = setup_chart_style()
    fig, (ax_main, ax_overall) = plt.subplots(1, 2, figsize=(12, 5),
                                               gridspec_kw={'width_ratios': [3, 1]})
    fig.patch.set_facecolor('#0d1117')

    # Main metrics chart
    ax_main.set_facecolor('#161b22')
    metrics = ['mfcc_similarity', 'chroma_similarity', 'brightness_similarity',
               'tempo_similarity', 'frequency_balance_similarity', 'energy_similarity']
    metric_labels = ['Timbre (MFCC)', 'Harmony (Chroma)', 'Brightness',
                     'Tempo', 'Frequency Balance', 'Energy']
    values = [results['comparison'].get(m, 0) * 100 for m in metrics]
    # Temporal components (time-aligned; together 50% of overall)
    _t = results['comparison'].get('temporal') or {}
    for _k, _lbl in (('chroma_corr', 'Chroma (in time)'), ('mel_corr', 'Log-mel (in time)'),
                     ('onset_f1', 'Onsets F1'), ('envelope_corr', 'RMS envelope')):
        if _k in _t:
            metric_labels.append(_lbl)
            values.append(_t[_k] * 100)

    # Gradient colors based on value
    def get_color(v):
        if v >= 80:
            return '#238636'  # Dark green
        elif v >= 70:
            return '#3fb950'  # Green
        elif v >= 60:
            return '#9e6a03'  # Dark yellow
        elif v >= 50:
            return '#d29922'  # Yellow
        else:
            return '#f85149'  # Red

    colors = [get_color(v) for v in values]

    # Add weight indicators (must match actual weights in compare_audio())
    weights = {'Timbre (MFCC)': 20, 'Harmony (Chroma)': 5, 'Brightness': 15,
               'Tempo': 5, 'Frequency Balance': 40, 'Energy': 15}
    # static terms make up 50% of overall (weights above are within that half); temporal rows
    # are equal quarters of the other 50%
    weights = {k: v / 2 for k, v in weights.items()}
    weights.update({'Chroma (in time)': 12.5, 'Log-mel (in time)': 12.5,
                    'Onsets F1': 12.5, 'RMS envelope': 12.5})

    bars = ax_main.barh(metric_labels, values, color=colors, alpha=0.9,
                        edgecolor=[c.replace('f8', 'ff').replace('3f', '5f') for c in colors],
                        linewidth=1.5)
    ax_main.set_xlim(0, 105)
    ax_main.set_xlabel('Similarity Score (%)', fontsize=12)
    ax_main.grid(True, alpha=0.15, axis='x', linestyle='--')
    ax_main.set_axisbelow(True)

    # Add value and weight labels
    for bar, val, label in zip(bars, values, metric_labels):
        # Value label
        ax_main.text(val + 1.5, bar.get_y() + bar.get_height()/2, f'{val:.0f}%',
                     va='center', fontsize=11, color='#c9d1d9', fontweight='bold')
        # Weight indicator (smaller, gray)
        weight = weights.get(label, 0)
        ax_main.text(2, bar.get_y() + bar.get_height()/2, f'({weight:g}%)',
                     va='center', fontsize=9, color='#6e7681', alpha=0.8)

    # Add threshold lines
    ax_main.axvline(x=70, color='#3fb950', linestyle=':', alpha=0.4, linewidth=1)
    ax_main.axvline(x=50, color='#d29922', linestyle=':', alpha=0.4, linewidth=1)

    # Overall score gauge
    ax_overall.set_facecolor('#161b22')
    overall = results['comparison'].get('overall_similarity', 0) * 100

    # Create a semi-circular gauge
    theta = np.linspace(np.pi, 0, 100)
    r = 1

    # Handle NaN overall score
    if np.isnan(overall):
        overall = 0.0

    # Background arc (gray)
    ax_overall.plot(r * np.cos(theta), r * np.sin(theta), color='#30363d', linewidth=20, solid_capstyle='round')

    # Value arc
    filled_theta = np.linspace(np.pi, np.pi - (overall/100) * np.pi, max(1, int(overall)))
    arc_color = get_color(overall)
    if len(filled_theta) > 1:
        ax_overall.plot(r * np.cos(filled_theta), r * np.sin(filled_theta),
                       color=arc_color, linewidth=18, solid_capstyle='round')

    # Center text
    ax_overall.text(0, 0.15, f'{overall:.1f}%', ha='center', va='center',
                    fontsize=28, fontweight='bold', color='#c9d1d9')
    ax_overall.text(0, -0.15, 'OVERALL', ha='center', va='center',
                    fontsize=10, color='#8b949e')

    ax_overall.set_xlim(-1.3, 1.3)
    ax_overall.set_ylim(-0.5, 1.2)
    ax_overall.set_aspect('equal')
    ax_overall.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
    plt.close()

def generate_spectrogram_chart(audio_path, output_path, title, duration=30):
    """Generate mel spectrogram chart for a single audio file with colorbar."""
    plt = setup_chart_style()
    y = load_audio(audio_path, duration=duration)
    if y is None:
        return False

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    try:
        # Use mel spectrogram for better perceptual relevance
        S = librosa.feature.melspectrogram(y=y, sr=22050, n_mels=128, fmax=8000)
        S_db = librosa.power_to_db(S, ref=np.max)

        # Plot with improved colormap
        img = librosa.display.specshow(
            S_db, sr=22050, x_axis='time', y_axis='mel',
            ax=ax, cmap='inferno', vmin=-80, vmax=0
        )

        # Add colorbar with proper styling
        cbar = fig.colorbar(img, ax=ax, format='%+2.0f dB', pad=0.02)
        cbar.ax.yaxis.set_tick_params(color='#8b949e')
        cbar.outline.set_edgecolor('#30363d')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#8b949e')

        ax.set_ylabel('Frequency (Hz)', fontsize=11)
        ax.set_xlabel('Time (s)', fontsize=11)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
        plt.close()
        return True
    except Exception as e:
        plt.close()
        return False

def generate_chromagram_chart(audio_path, output_path, title, duration=30):
    """Generate chromagram chart for a single audio file with colorbar."""
    plt = setup_chart_style()
    y = load_audio(audio_path, duration=duration)
    if y is None:
        return False

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    try:
        # Use CQT chroma with better parameters
        chroma = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=512, n_chroma=12)

        # Plot with improved colormap (BuPu works well for chroma)
        img = librosa.display.specshow(
            chroma, sr=22050, x_axis='time', y_axis='chroma',
            ax=ax, cmap='BuPu', vmin=0, vmax=1
        )

        # Add colorbar
        cbar = fig.colorbar(img, ax=ax, format='%.1f', pad=0.02)
        cbar.ax.yaxis.set_tick_params(color='#8b949e')
        cbar.outline.set_edgecolor('#30363d')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#8b949e')
        cbar.set_label('Intensity', color='#8b949e')

        ax.set_ylabel('Pitch Class', fontsize=11)
        ax.set_xlabel('Time (s)', fontsize=11)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
        plt.close()
        return True
    except Exception as e:
        plt.close()
        return False

def generate_waveform_chart(original_path, rendered_path, output_path, duration=30):
    """Generate side-by-side waveform comparison chart."""
    plt = setup_chart_style()
    orig_y = load_audio(original_path, duration=duration)
    rend_y = load_audio(rendered_path, duration=duration)

    if orig_y is None or rend_y is None:
        return False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.patch.set_facecolor('#0d1117')

    # Normalize lengths
    min_len = min(len(orig_y), len(rend_y))
    orig_y = orig_y[:min_len]
    rend_y = rend_y[:min_len]

    # Time axis
    time = np.linspace(0, min_len / 22050, min_len)

    # Original waveform
    ax1.set_facecolor('#161b22')
    ax1.fill_between(time, orig_y, alpha=0.7, color='#58a6ff', linewidth=0)
    ax1.plot(time, orig_y, color='#79c0ff', linewidth=0.3, alpha=0.5)
    ax1.set_ylabel('Original', fontsize=11)
    ax1.set_ylim(-1, 1)
    ax1.grid(True, alpha=0.15, linestyle='--')
    ax1.axhline(y=0, color='#30363d', linewidth=0.5)

    # Rendered waveform
    ax2.set_facecolor('#161b22')
    ax2.fill_between(time, rend_y, alpha=0.7, color='#3fb950', linewidth=0)
    ax2.plot(time, rend_y, color='#7ee787', linewidth=0.3, alpha=0.5)
    ax2.set_ylabel('Rendered', fontsize=11)
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylim(-1, 1)
    ax2.grid(True, alpha=0.15, linestyle='--')
    ax2.axhline(y=0, color='#30363d', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
    plt.close()
    return True


def generate_onset_chart(original_path, rendered_path, output_path, duration=30):
    """Generate onset strength comparison chart."""
    plt = setup_chart_style()
    orig_y = load_audio(original_path, duration=duration)
    rend_y = load_audio(rendered_path, duration=duration)

    if orig_y is None or rend_y is None:
        return False

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    # Compute onset envelopes
    orig_onset = librosa.onset.onset_strength(y=orig_y, sr=22050)
    rend_onset = librosa.onset.onset_strength(y=rend_y, sr=22050)

    # Time axis (onset frames)
    times_orig = librosa.times_like(orig_onset, sr=22050)
    times_rend = librosa.times_like(rend_onset, sr=22050)

    # Normalize for comparison
    orig_onset = orig_onset / (np.max(orig_onset) + 1e-10)
    rend_onset = rend_onset / (np.max(rend_onset) + 1e-10)

    # Plot
    ax.fill_between(times_orig, orig_onset, alpha=0.4, color='#58a6ff', label='Original')
    ax.plot(times_orig, orig_onset, color='#79c0ff', linewidth=1, alpha=0.8)

    ax.fill_between(times_rend, rend_onset, alpha=0.4, color='#3fb950', label='Rendered')
    ax.plot(times_rend, rend_onset, color='#7ee787', linewidth=1, alpha=0.8)

    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel('Onset Strength (normalized)', fontsize=11)
    ax.legend(loc='upper right', facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
    ax.grid(True, alpha=0.15, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
    plt.close()
    return True


def generate_mfcc_comparison_chart(original_path, rendered_path, output_path, duration=30):
    """Generate MFCC comparison heatmaps."""
    plt = setup_chart_style()
    orig_y = load_audio(original_path, duration=duration)
    rend_y = load_audio(rendered_path, duration=duration)

    if orig_y is None or rend_y is None:
        return False

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5),
                                         gridspec_kw={'width_ratios': [1, 1, 0.4]})
    fig.patch.set_facecolor('#0d1117')

    # Compute MFCCs
    orig_mfcc = librosa.feature.mfcc(y=orig_y, sr=22050, n_mfcc=13)
    rend_mfcc = librosa.feature.mfcc(y=rend_y, sr=22050, n_mfcc=13)

    # Original MFCC
    ax1.set_facecolor('#161b22')
    img1 = librosa.display.specshow(orig_mfcc, sr=22050, x_axis='time', ax=ax1, cmap='viridis')
    ax1.set_ylabel('MFCC Coefficient', fontsize=11)
    ax1.set_xlabel('Time (s)', fontsize=11)
    ax1.set_title('Original', fontsize=12, color='#58a6ff')

    # Rendered MFCC
    ax2.set_facecolor('#161b22')
    img2 = librosa.display.specshow(rend_mfcc, sr=22050, x_axis='time', ax=ax2, cmap='viridis')
    ax2.set_ylabel('')
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_title('Rendered', fontsize=12, color='#3fb950')

    # Add colorbar
    cbar = fig.colorbar(img2, ax=[ax1, ax2], format='%+2.0f', pad=0.02, shrink=0.8)
    cbar.ax.yaxis.set_tick_params(color='#8b949e')
    cbar.outline.set_edgecolor('#30363d')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#8b949e')

    # MFCC mean comparison (bar chart)
    ax3.set_facecolor('#161b22')
    orig_mean = np.mean(orig_mfcc, axis=1)
    rend_mean = np.mean(rend_mfcc, axis=1)

    y_pos = np.arange(13)
    width = 0.35

    ax3.barh(y_pos - width/2, orig_mean, width, label='Original', color='#58a6ff', alpha=0.8)
    ax3.barh(y_pos + width/2, rend_mean, width, label='Rendered', color='#3fb950', alpha=0.8)
    ax3.set_xlabel('Mean Value', fontsize=10)
    ax3.set_ylabel('MFCC #', fontsize=10)
    ax3.set_yticks(y_pos)
    ax3.legend(loc='lower right', facecolor='#21262d', edgecolor='#30363d',
               labelcolor='#c9d1d9', fontsize=9)
    ax3.grid(True, alpha=0.15, axis='x', linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
    plt.close()
    return True


def generate_comparison_charts(results, original_path, rendered_path, output_dir):
    """Generate all comparison charts as separate files."""
    import os
    from pathlib import Path

    output_dir = Path(output_dir)
    charts = {}

    print("Generating frequency bands chart...")
    freq_path = output_dir / "chart_frequency.png"
    generate_frequency_bands_chart(results, str(freq_path))
    charts['frequency'] = str(freq_path)

    print("Generating similarity chart...")
    sim_path = output_dir / "chart_similarity.png"
    generate_similarity_chart(results, str(sim_path))
    charts['similarity'] = str(sim_path)

    print("Generating original spectrogram (mel)...")
    spec_orig_path = output_dir / "chart_spectrogram_original.png"
    if generate_spectrogram_chart(original_path, str(spec_orig_path), "Original - Mel Spectrogram"):
        charts['spectrogram_original'] = str(spec_orig_path)

    print("Generating rendered spectrogram (mel)...")
    spec_rend_path = output_dir / "chart_spectrogram_rendered.png"
    if generate_spectrogram_chart(rendered_path, str(spec_rend_path), "Rendered - Mel Spectrogram"):
        charts['spectrogram_rendered'] = str(spec_rend_path)

    print("Generating original chromagram...")
    chroma_orig_path = output_dir / "chart_chromagram_original.png"
    if generate_chromagram_chart(original_path, str(chroma_orig_path), "Original - Chromagram"):
        charts['chromagram_original'] = str(chroma_orig_path)

    print("Generating rendered chromagram...")
    chroma_rend_path = output_dir / "chart_chromagram_rendered.png"
    if generate_chromagram_chart(rendered_path, str(chroma_rend_path), "Rendered - Chromagram"):
        charts['chromagram_rendered'] = str(chroma_rend_path)

    print("Generating waveform comparison...")
    wave_path = output_dir / "chart_waveform.png"
    if generate_waveform_chart(original_path, rendered_path, str(wave_path)):
        charts['waveform'] = str(wave_path)

    print("Generating onset strength comparison...")
    onset_path = output_dir / "chart_onset.png"
    if generate_onset_chart(original_path, rendered_path, str(onset_path)):
        charts['onset'] = str(onset_path)

    print("Generating MFCC comparison...")
    mfcc_path = output_dir / "chart_mfcc.png"
    if generate_mfcc_comparison_chart(original_path, rendered_path, str(mfcc_path)):
        charts['mfcc'] = str(mfcc_path)

    print(f"Generated {len(charts)} charts in {output_dir}")
    return charts

def save_comparison_json(results, output_path):
    """Save comparison results as JSON for HTML report generation."""
    stamp_editability(results)  # spec 003: generation_mode + editability at the top level
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    log(f"Comparison JSON saved: {output_path}")

def generate_comparison_chart(results, original_path, rendered_path, output_path):
    """Generate a comprehensive comparison chart as PNG (legacy single-image mode)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path

    # If output_path is a directory or ends with /, generate multiple charts
    output_dir = Path(output_path).parent
    if output_path.endswith('/') or Path(output_path).is_dir():
        output_dir = Path(output_path)

    # NEVER write charts to current directory - must be in cache
    if str(output_dir) in ['.', '', './', '/']:
        print(f"ERROR: Refusing to write charts to root/current directory. Use absolute path.", file=sys.stderr)
        print(f"  Got: {output_path}", file=sys.stderr)
        return {}

    # Ensure output directory exists and is in cache
    output_dir = output_dir.resolve()
    if '.cache' not in str(output_dir) and '/tmp' not in str(output_dir):
        print(f"WARNING: Charts should be in .cache directory, got: {output_dir}", file=sys.stderr)

    output_dir.mkdir(parents=True, exist_ok=True)

    save_comparison_json(results, str(output_dir / "comparison.json"))

    # Generate individual charts in same directory
    generate_comparison_charts(results, original_path, rendered_path, str(output_dir))

    # Also generate combined chart for backwards compatibility
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.patch.set_facecolor('#0d1117')

    # Style setup
    plt.rcParams['text.color'] = '#c9d1d9'
    plt.rcParams['axes.labelcolor'] = '#c9d1d9'
    plt.rcParams['axes.edgecolor'] = '#30363d'
    plt.rcParams['xtick.color'] = '#8b949e'
    plt.rcParams['ytick.color'] = '#8b949e'

    # Load audio for visualizations
    orig_y = load_audio(original_path, duration=30)
    rend_y = load_audio(rendered_path, duration=30)

    # 1. Frequency band comparison
    ax1 = axes[0, 0]
    ax1.set_facecolor('#161b22')
    bands = ['sub_bass', 'bass', 'low_mid', 'mid', 'high_mid', 'high']
    band_labels = ['Sub\nBass', 'Bass', 'Low\nMid', 'Mid', 'High\nMid', 'High']
    x = np.arange(len(bands))
    width = 0.35

    orig_vals = [results['original']['bands'].get(b, 0) * 100 for b in bands]
    rend_vals = [results['rendered']['bands'].get(b, 0) * 100 for b in bands]

    ax1.bar(x - width/2, orig_vals, width, label='Original', color='#58a6ff', alpha=0.8)
    ax1.bar(x + width/2, rend_vals, width, label='Rendered', color='#3fb950', alpha=0.8)

    ax1.set_ylabel('Energy %', fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(band_labels, fontsize=9)
    ax1.legend(loc='upper right', facecolor='#21262d', edgecolor='#30363d')
    ax1.grid(True, alpha=0.2, axis='y')

    # 2. Similarity scores
    ax2 = axes[0, 1]
    ax2.set_facecolor('#161b22')
    metrics = ['mfcc_similarity', 'chroma_similarity', 'brightness_similarity',
               'tempo_similarity', 'frequency_balance_similarity', 'energy_similarity']
    metric_labels = ['Timbre', 'Harmony', 'Brightness', 'Tempo', 'Freq Balance', 'Energy']
    values = [results['comparison'].get(m, 0) * 100 for m in metrics]
    colors = ['#3fb950' if v >= 70 else '#d29922' if v >= 50 else '#f85149' for v in values]

    bars = ax2.barh(metric_labels, values, color=colors, alpha=0.8)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel('Similarity %', fontsize=10)
    ax2.grid(True, alpha=0.2, axis='x')

    for bar, val in zip(bars, values):
        ax2.text(val + 2, bar.get_y() + bar.get_height()/2, f'{val:.0f}%',
                va='center', fontsize=9, color='#c9d1d9')

    # 3. Spectrogram - Original
    ax3 = axes[1, 0]
    ax3.set_facecolor('#161b22')
    try:
        if orig_y is not None:
            D_orig = librosa.amplitude_to_db(np.abs(librosa.stft(orig_y)), ref=np.max)
            img = librosa.display.specshow(D_orig, sr=22050, x_axis='time', y_axis='hz', ax=ax3, cmap='magma')
            ax3.set_ylim(0, 8000)
    except Exception as e:
        ax3.text(0.5, 0.5, f'Spectrogram unavailable', ha='center', va='center',
                transform=ax3.transAxes, color='#8b949e')

    # 4. Spectrogram - Rendered
    ax4 = axes[1, 1]
    ax4.set_facecolor('#161b22')
    try:
        if rend_y is not None:
            D_rend = librosa.amplitude_to_db(np.abs(librosa.stft(rend_y)), ref=np.max)
            librosa.display.specshow(D_rend, sr=22050, x_axis='time', y_axis='hz', ax=ax4, cmap='magma')
            ax4.set_ylim(0, 8000)
    except Exception as e:
        ax4.text(0.5, 0.5, f'Spectrogram unavailable', ha='center', va='center',
                transform=ax4.transAxes, color='#8b949e')

    # 5. Chromagram - Original
    ax5 = axes[2, 0]
    ax5.set_facecolor('#161b22')
    try:
        if orig_y is not None:
            chroma_orig = librosa.feature.chroma_cqt(y=orig_y, sr=22050)
            librosa.display.specshow(chroma_orig, sr=22050, x_axis='time', y_axis='chroma', ax=ax5, cmap='coolwarm')
    except Exception as e:
        ax5.text(0.5, 0.5, f'Chromagram unavailable', ha='center', va='center',
                transform=ax5.transAxes, color='#8b949e')

    # 6. Chromagram - Rendered
    ax6 = axes[2, 1]
    ax6.set_facecolor('#161b22')
    try:
        if rend_y is not None:
            chroma_rend = librosa.feature.chroma_cqt(y=rend_y, sr=22050)
            librosa.display.specshow(chroma_rend, sr=22050, x_axis='time', y_axis='chroma', ax=ax6, cmap='coolwarm')
    except Exception as e:
        ax6.text(0.5, 0.5, f'Chromagram unavailable', ha='center', va='center',
                transform=ax6.transAxes, color='#8b949e')

    # Overall score is shown in the report, not embedded in image
    overall = results['comparison'].get('overall_similarity', 0) * 100

    # Adjust layout
    plt.tight_layout()

    # Save
    plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
    plt.close()
    print(f"Chart saved: {output_path}")

def compare_stems(stem_pairs, duration=60, window_size=5.0, synth_config_path=None, sections=None):
    """Compare multiple stem pairs and generate per-stem analysis.

    Args:
        stem_pairs: Dict of {stem_name: (original_path, rendered_path)}
        duration: Max duration to analyze
        window_size: Time window size in seconds for temporal analysis
        synth_config_path: Path to synth_config.json for known BPM (avoids re-detection errors)
        sections: Optional list of section dicts (start/end seconds) from
                  smart_analysis.json. When provided, populates by_section per stem
                  so comparison aligns to musical structure rather than fixed windows.

    Returns:
        Dict with per-stem results and aggregated metrics
    """
    results = {
        'stems': {},
        'windowed': {},
        'by_section': {},
        'aggregate': {}
    }

    total_weight = 0
    weighted_similarity = 0

    # Weight each stem by importance
    stem_weights = {
        'melodic': 0.45,  # Most important - carries the melody
        'drums': 0.30,    # Rhythm is critical
        'bass': 0.25,     # Foundation
    }

    for stem_name, (orig_path, rend_path) in stem_pairs.items():
        if not orig_path or not rend_path:
            log(f"Skipping {stem_name}: missing files")
            continue

        if not os.path.exists(orig_path) or not os.path.exists(rend_path):
            log(f"Skipping {stem_name}: file not found")
            continue

        log(f"\n{'='*40}")
        log(f"Comparing {stem_name} stem")
        log(f"{'='*40}")

        # Full comparison (pass config for known BPM to avoid re-detection errors)
        stem_result = compare_audio(orig_path, rend_path, duration, synth_config_path=synth_config_path)
        if stem_result is None:
            continue

        results['stems'][stem_name] = stem_result

        # Time-windowed comparison
        windows = compare_windowed(orig_path, rend_path, duration, window_size)
        results['windowed'][stem_name] = windows

        # Section-aligned comparison (only if sections provided)
        if sections:
            section_results = compare_by_sections(orig_path, rend_path, sections, duration)
            results['by_section'][stem_name] = section_results

        # Aggregate weighted similarity
        weight = stem_weights.get(stem_name, 0.33)
        total_weight += weight
        weighted_similarity += stem_result['comparison']['overall_similarity'] * weight

    # Calculate aggregate metrics
    if total_weight > 0:
        results['aggregate']['weighted_overall'] = weighted_similarity / total_weight

        # Section-aware aggregate: weighted mean of per-stem section_aware_similarity.
        # Each compare_audio() call already computed this via fixed 10s windows.
        # Falls back to weighted_overall when unavailable.
        try:
            _sec_weighted = 0.0
            _sec_total_w = 0.0
            for _sn, _sr in results['stems'].items():
                _sas = _sr.get('comparison', {}).get('section_aware_similarity')
                if _sas is not None:
                    _w = stem_weights.get(_sn, 0.33)
                    _sec_weighted += float(_sas) * _w
                    _sec_total_w += _w
            if _sec_total_w > 0:
                results['aggregate']['section_aware_similarity'] = _sec_weighted / _sec_total_w
            else:
                results['aggregate']['section_aware_similarity'] = results['aggregate']['weighted_overall']
        except Exception:
            results['aggregate']['section_aware_similarity'] = results['aggregate']['weighted_overall']

        # Find worst performing sections across all stems
        worst_sections = []
        for stem_name, windows in results['windowed'].items():
            for w in windows:
                if w['similarity'] < 0.6:  # Threshold for "bad" section
                    worst_sections.append({
                        'stem': stem_name,
                        'time_start': w['time_start'],
                        'time_end': w['time_end'],
                        'similarity': w['similarity'],
                        'issues': w.get('issues', [])
                    })

        # Sort by similarity (worst first)
        worst_sections.sort(key=lambda x: x['similarity'])
        results['aggregate']['worst_sections'] = worst_sections[:10]  # Top 10 worst

        # Per-stem summary
        results['aggregate']['per_stem'] = {}
        for stem_name, stem_result in results['stems'].items():
            results['aggregate']['per_stem'][stem_name] = {
                'overall': stem_result['comparison']['overall_similarity'],
                'mfcc': stem_result['comparison']['mfcc_similarity'],
                'freq_balance': stem_result['comparison']['frequency_balance_similarity'],
                'energy': stem_result['comparison']['energy_similarity'],
                'temporal': stem_result['comparison'].get('temporal', {}).get('temporal_similarity'),
            }

        # Section-aligned worst list (preferred over fixed windows when sections present)
        if results.get('by_section'):
            worst_by_section = []
            for stem_name, sec_list in results['by_section'].items():
                for ss in sec_list or []:
                    if ss['similarity'] < 0.7:
                        worst_by_section.append({
                            'stem': stem_name,
                            'section_idx': ss['section_idx'],
                            'time_start': ss['time_start'],
                            'time_end': ss['time_end'],
                            'similarity': ss['similarity'],
                            'issues': ss.get('issues', []),
                            'dominant_chord': ss.get('dominant_chord'),
                            'energy_label': ss.get('energy_label'),
                        })
            worst_by_section.sort(key=lambda x: x['similarity'])
            results['aggregate']['worst_by_section'] = worst_by_section[:10]

            # Per-section aggregate across stems (mean similarity per section)
            per_section_mean = {}
            for stem_name, sec_list in results['by_section'].items():
                for ss in sec_list or []:
                    idx = ss['section_idx']
                    per_section_mean.setdefault(idx, {
                        'section_idx': idx,
                        'time_start': ss['time_start'],
                        'time_end': ss['time_end'],
                        'per_stem': {},
                    })
                    per_section_mean[idx]['per_stem'][stem_name] = ss['similarity']
            for entry in per_section_mean.values():
                vals = list(entry['per_stem'].values())
                entry['mean_similarity'] = float(sum(vals) / len(vals)) if vals else 0.0
            results['aggregate']['per_section'] = sorted(
                per_section_mean.values(), key=lambda e: e['section_idx']
            )

    return results


def compare_windowed(original_path, rendered_path, duration=60, window_size=5.0):
    """Compare audio in time windows to find problematic sections.

    Args:
        original_path: Path to original audio
        rendered_path: Path to rendered audio
        duration: Max duration to analyze
        window_size: Size of each window in seconds

    Returns:
        List of window results with similarity scores and identified issues
    """
    sr = 22050
    orig_y = load_audio(original_path, sr=sr, duration=duration)
    rend_y = load_audio(rendered_path, sr=sr, duration=duration)

    if orig_y is None or rend_y is None:
        return []

    # Normalize lengths
    min_len = min(len(orig_y), len(rend_y))
    orig_y = orig_y[:min_len]
    rend_y = rend_y[:min_len]

    window_samples = int(window_size * sr)
    num_windows = min_len // window_samples
    windows = []

    for i in range(num_windows):
        start = i * window_samples
        end = start + window_samples

        orig_window = orig_y[start:end]
        rend_window = rend_y[start:end]

        # Compute features for this window
        orig_mfcc = compute_mfcc_features(orig_window, sr)
        rend_mfcc = compute_mfcc_features(rend_window, sr)

        orig_bands = compute_frequency_bands(orig_window, sr)
        rend_bands = compute_frequency_bands(rend_window, sr)

        orig_rms = np.sqrt(np.mean(orig_window ** 2))
        rend_rms = np.sqrt(np.mean(rend_window ** 2))

        # Compute similarities
        mfcc_sim = 1 - cosine(orig_mfcc, rend_mfcc) if np.sum(orig_mfcc) != 0 else 0

        # Use MAE for frequency bands (not cosine — cosine hides per-band magnitude errors)
        orig_band_arr = np.array(list(orig_bands.values()))
        rend_band_arr = np.array(list(rend_bands.values()))
        if np.sum(orig_band_arr) > 0:
            band_diffs = np.abs(orig_band_arr - rend_band_arr)
            band_sim = float(max(0, 1.0 - np.mean(band_diffs) * 5))  # Scale MAE to 0-1
            # Penalty if any band is off by >15%
            max_diff = float(np.max(band_diffs))
            if max_diff > 0.15:
                band_sim *= max(0.5, 1.0 - (max_diff - 0.15) * 2)
        else:
            band_sim = 0

        energy_sim = min(orig_rms, rend_rms) / max(orig_rms, rend_rms, 1e-10)

        # Overall window similarity
        window_sim = 0.4 * mfcc_sim + 0.35 * band_sim + 0.25 * energy_sim

        # Identify issues in this window
        issues = []
        for band_name, orig_val in orig_bands.items():
            rend_val = rend_bands.get(band_name, 0)
            if orig_val > 0.01:  # Only check if original has content
                ratio = rend_val / orig_val
                if ratio < 0.5:
                    issues.append(f"{band_name} too quiet ({ratio:.0%})")
                elif ratio > 2.0:
                    issues.append(f"{band_name} too loud ({ratio:.0%})")

        if energy_sim < 0.5:
            if rend_rms < orig_rms:
                issues.append(f"overall too quiet ({energy_sim:.0%})")
            else:
                issues.append(f"overall too loud ({energy_sim:.0%})")

        windows.append({
            'window_index': i,
            'time_start': i * window_size,
            'time_end': (i + 1) * window_size,
            'similarity': float(window_sim),
            'mfcc_similarity': float(mfcc_sim),
            'band_similarity': float(band_sim),
            'energy_similarity': float(energy_sim),
            'bands_original': {k: float(v) for k, v in orig_bands.items()},
            'bands_rendered': {k: float(v) for k, v in rend_bands.items()},
            'issues': issues,
        })

    return windows


def compare_by_sections(original_path, rendered_path, sections, duration=60):
    """Compare audio segment-by-segment using section boundaries from smart_analyze.

    Unlike compare_windowed (fixed 5s grid), this aligns to musical structure:
    each section in the original (intro/verse/drop/etc.) is scored against the
    same time range in the rendered audio, so a static loop is correctly
    penalised against a dynamic original.

    Args:
        original_path, rendered_path: audio file paths
        sections: list of dicts with 'start', 'end' (seconds), as produced by
                  smart_analyze.py
        duration: max duration to load

    Returns:
        list of per-section dicts: section_idx, time_start, time_end, similarity,
        mfcc_similarity, band_similarity, energy_similarity, bands_original,
        bands_rendered, issues, plus any pass-through fields (dominant_chord,
        energy_label, onset_density). Empty list if inputs missing.
    """
    if not sections:
        return []

    sr = 22050
    orig_y = load_audio(original_path, sr=sr, duration=duration)
    rend_y = load_audio(rendered_path, sr=sr, duration=duration)
    if orig_y is None or rend_y is None:
        return []

    min_len = min(len(orig_y), len(rend_y))
    orig_y = orig_y[:min_len]
    rend_y = rend_y[:min_len]
    audio_dur = min_len / sr

    out = []
    for idx, sec in enumerate(sections):
        s = float(sec.get("start", 0.0))
        e = float(sec.get("end", s))
        # Clip to available audio
        s = max(0.0, min(s, audio_dur))
        e = max(0.0, min(e, audio_dur))
        if e - s < 0.5:  # too short to score reliably
            continue

        s_idx = int(s * sr)
        e_idx = int(e * sr)
        ow = orig_y[s_idx:e_idx]
        rw = rend_y[s_idx:e_idx]
        if len(ow) == 0 or len(rw) == 0:
            continue

        # Features
        try:
            o_mfcc = compute_mfcc_features(ow, sr)
            r_mfcc = compute_mfcc_features(rw, sr)
        except Exception:
            continue
        o_bands = compute_frequency_bands(ow, sr)
        r_bands = compute_frequency_bands(rw, sr)
        o_rms = float(np.sqrt(np.mean(ow ** 2)))
        r_rms = float(np.sqrt(np.mean(rw ** 2)))

        # MFCC sim (NaN-safe)
        if np.sum(o_mfcc) == 0 or np.sum(r_mfcc) == 0:
            mfcc_sim = 0.0
        else:
            mfcc_sim = 1 - cosine(o_mfcc, r_mfcc)
            if np.isnan(mfcc_sim):
                mfcc_sim = 0.0

        # Band sim (MAE + per-band penalty, same approach as compare_audio)
        o_arr = np.array(list(o_bands.values()))
        r_arr = np.array(list(r_bands.values()))
        if np.sum(o_arr) > 0:
            diffs = np.abs(o_arr - r_arr)
            band_sim = float(max(0.0, 1.0 - np.mean(diffs) * 2))
            max_diff = float(np.max(diffs))
            if max_diff > 0.15:
                band_sim = max(0.0, band_sim - (max_diff - 0.15) * 2)
        else:
            band_sim = 0.0
            diffs = np.zeros_like(o_arr)

        energy_sim = min(o_rms, r_rms) / max(o_rms, r_rms, 1e-10)

        # Same weights as the master compare to keep section/overall comparable
        section_sim = (
            0.40 * band_sim +
            0.20 * mfcc_sim +
            0.15 * energy_sim +
            # brightness/tempo/chroma collapsed into MFCC for short windows
            0.25 * mfcc_sim
        )

        # Issues (which bands are off)
        issues = []
        for band_name, ov in o_bands.items():
            rv = r_bands.get(band_name, 0.0)
            if ov > 0.01:
                ratio = rv / ov
                if ratio < 0.5:
                    issues.append(f"{band_name} too quiet ({ratio:.0%})")
                elif ratio > 2.0:
                    issues.append(f"{band_name} too loud ({ratio:.0%})")
        if energy_sim < 0.5:
            if r_rms < o_rms:
                issues.append(f"overall too quiet ({energy_sim:.0%})")
            else:
                issues.append(f"overall too loud ({energy_sim:.0%})")

        out.append({
            "section_idx": idx,
            "time_start": float(s),
            "time_end": float(e),
            "duration": float(e - s),
            "similarity": float(section_sim),
            "mfcc_similarity": float(mfcc_sim),
            "band_similarity": float(band_sim),
            "energy_similarity": float(energy_sim),
            "bands_original": {k: float(v) for k, v in o_bands.items()},
            "bands_rendered": {k: float(v) for k, v in r_bands.items()},
            "rms_original": o_rms,
            "rms_rendered": r_rms,
            "issues": issues,
            # Pass-through context from smart_analyze (handy for the LLM prompt)
            "dominant_chord": sec.get("dominant_chord"),
            "chord_progression": sec.get("chord_progression"),
            "energy_label": sec.get("energy_label"),
            "onset_density": sec.get("onset_density"),
        })

    return out


def load_sections_json(sections_json_path):
    """Load sections array from a smart_analysis.json. Returns [] on failure."""
    if not sections_json_path:
        return []
    try:
        with open(sections_json_path) as f:
            data = json.load(f)
        return data.get("sections", []) or []
    except Exception as e:
        log(f"Warning: could not load sections from {sections_json_path}: {e}")
        return []


def generate_stem_comparison_charts(stem_results, output_dir):
    """Generate comparison charts for each stem and aggregate view."""
    import os
    from pathlib import Path

    output_dir = Path(output_dir)
    charts = {}

    plt = setup_chart_style()

    # 1. Per-stem similarity overview
    if stem_results.get('aggregate', {}).get('per_stem'):
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        stems = list(stem_results['aggregate']['per_stem'].keys())
        metrics = ['overall', 'mfcc', 'freq_balance', 'energy']
        x = np.arange(len(stems))
        width = 0.2
        colors = ['#58a6ff', '#3fb950', '#d29922', '#f85149']

        for i, metric in enumerate(metrics):
            values = [stem_results['aggregate']['per_stem'][s].get(metric, 0) * 100 for s in stems]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title(), color=colors[i], alpha=0.85)

        ax.set_ylabel('Similarity (%)')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels([s.title() for s in stems])
        ax.legend(loc='upper right', facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax.grid(True, alpha=0.15, axis='y')
        ax.set_ylim(0, 105)

        chart_path = output_dir / "chart_stem_overview.png"
        plt.tight_layout()
        plt.savefig(chart_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
        plt.close()
        charts['stem_overview'] = str(chart_path)

    # 2. Time-windowed similarity heatmap for each stem
    for stem_name, windows in stem_results.get('windowed', {}).items():
        if not windows:
            continue

        fig, ax = plt.subplots(figsize=(14, 4))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        times = [w['time_start'] for w in windows]
        similarities = [w['similarity'] * 100 for w in windows]

        # Color based on similarity
        colors = []
        for s in similarities:
            if s >= 80:
                colors.append('#238636')
            elif s >= 60:
                colors.append('#3fb950')
            elif s >= 40:
                colors.append('#d29922')
            else:
                colors.append('#f85149')

        bars = ax.bar(times, similarities, width=windows[0]['time_end'] - windows[0]['time_start'] - 0.1,
                      color=colors, alpha=0.85, edgecolor='#30363d')

        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Similarity (%)')
        ax.set_title(f'{stem_name.title()} Stem - Temporal Similarity', color='#c9d1d9')
        ax.set_ylim(0, 105)
        ax.axhline(y=70, color='#3fb950', linestyle='--', alpha=0.5, label='Target (70%)')
        ax.legend(loc='lower right', facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax.grid(True, alpha=0.15, axis='y')

        chart_path = output_dir / f"chart_stem_{stem_name}_temporal.png"
        plt.tight_layout()
        plt.savefig(chart_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
        plt.close()
        charts[f'{stem_name}_temporal'] = str(chart_path)

    # 3. Worst sections summary
    worst = stem_results.get('aggregate', {}).get('worst_sections', [])
    if worst:
        fig, ax = plt.subplots(figsize=(12, 6))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        labels = [f"{w['stem']} {w['time_start']:.0f}-{w['time_end']:.0f}s" for w in worst[:10]]
        values = [w['similarity'] * 100 for w in worst[:10]]
        colors = ['#f85149' if v < 40 else '#d29922' if v < 60 else '#3fb950' for v in values]

        ax.barh(labels, values, color=colors, alpha=0.85)
        ax.set_xlabel('Similarity (%)')
        ax.set_title('Worst Performing Sections', color='#c9d1d9')
        ax.set_xlim(0, 100)
        ax.grid(True, alpha=0.15, axis='x')

        # Add issue annotations
        for i, w in enumerate(worst[:10]):
            issues = w.get('issues', [])
            if issues:
                ax.annotate(', '.join(issues[:2]), xy=(values[i] + 2, i),
                           fontsize=8, color='#8b949e', va='center')

        chart_path = output_dir / "chart_worst_sections.png"
        plt.tight_layout()
        plt.savefig(chart_path, dpi=150, facecolor='#0d1117', edgecolor='none', bbox_inches='tight')
        plt.close()
        charts['worst_sections'] = str(chart_path)

    log(f"Generated {len(charts)} stem comparison charts")
    return charts


def main():
    global _QUIET_MODE

    parser = argparse.ArgumentParser(description='Compare rendered audio with original')
    parser.add_argument('original', nargs='?', help='Path to original audio file (for single-file mode)')
    parser.add_argument('rendered', nargs='?', help='Path to rendered audio file (for single-file mode)')
    parser.add_argument('-d', '--duration', type=float, default=60,
                       help='Max duration to analyze in seconds')
    parser.add_argument('-j', '--json', action='store_true',
                       help='Output as JSON')
    parser.add_argument('-c', '--chart', help='Output path for comparison chart PNG')
    parser.add_argument('--config', help='Path to synth_config.json for AI-derived tolerance')
    parser.add_argument('--control', default=None, metavar='PATH',
                        help='Audio of a DIFFERENT (same-genre) song, scored against the same original; '
                             'writes comparison.chance and comparison.margin_over_chance')

    # Per-stem comparison mode
    parser.add_argument('--stems', action='store_true',
                       help='Enable per-stem comparison mode')
    parser.add_argument('--original-bass', help='Path to original bass stem')
    parser.add_argument('--rendered-bass', help='Path to rendered bass stem')
    parser.add_argument('--original-drums', help='Path to original drums stem')
    parser.add_argument('--rendered-drums', help='Path to rendered drums stem')
    parser.add_argument('--original-melodic', help='Path to original melodic stem')
    parser.add_argument('--rendered-melodic', help='Path to rendered melodic stem')
    parser.add_argument('--output-dir', help='Output directory for stem comparison charts')
    parser.add_argument('--window-size', type=float, default=5.0,
                       help='Time window size for temporal analysis (seconds)')
    parser.add_argument('--sections-json',
                       help='Path to smart_analysis.json. When provided, populates by_section '
                            'so comparison aligns to musical structure (intro/verse/drop) '
                            'instead of fixed time windows.')
    parser.add_argument('-q', '--quiet', action='store_true',
                       help='Suppress progress messages (only output JSON)')
    parser.add_argument('--strudel', default=None, metavar='PATH',
                       help='Strudel source that produced the render. Runs the spec-003 editability '
                            '(replay) detector FIRST: on fail writes {"editability":"fail", '
                            '"comparison":null,...} and exits 3 without scoring; on pass stamps '
                            'generation_mode/editability into the results JSON.')
    parser.add_argument('--reuse-from', default=None, metavar='PATH',
                       help='A results JSON of an earlier compare (e.g. the calibration loop\'s best.cmp.json). Its analysis '
                            'is reused only when its provenance (original / rendered / control bytes, -d, --config, '
                            'compare code version) equals this call\'s; otherwise the analysis is computed as usual. '
                            'The editability verdict is always computed fresh from --strudel.')
    parser.add_argument('--perceptual', action='store_true',
                       help='Also write comparison.perceptual (MERT embedding similarity, perceptual.py): reported '
                            'only, no score reads it')
    parser.add_argument('-o', '--output', default=None, metavar='PATH',
                       help='Write the results JSON (or the editability-fail payload) to this path')

    args = parser.parse_args()

    if args.quiet:
        _QUIET_MODE = True

    # Enable quiet mode for JSON output (status to stderr, JSON to stdout)
    if args.json:
        _QUIET_MODE = True

    # Spec 003: the replay detector gates scoring. Runs before any audio is touched.
    global _EDITABILITY_STAMP
    if args.strudel:
        fields = run_editability_check(args.strudel)
        if fields["editability"] != "pass":
            payload = editability_fail_payload(fields)
            fail_path = args.output
            if fail_path is None and args.stems and args.output_dir:
                fail_path = os.path.join(args.output_dir, "stem_comparison.json")
            if fail_path is None and args.chart and not args.stems:
                _chart_dir = args.chart if (args.chart.endswith('/') or os.path.isdir(args.chart)) \
                    else os.path.dirname(args.chart)
                if _chart_dir and _chart_dir not in ('.', './', '/'):
                    fail_path = os.path.join(_chart_dir, "comparison.json")
            if fail_path:
                os.makedirs(os.path.dirname(os.path.abspath(fail_path)), exist_ok=True)
                with open(fail_path, 'w') as f:
                    json.dump(payload, f, indent=2)
            if args.json or not fail_path:
                print(json.dumps(payload, indent=2))
            for v in payload["editability_violations"]:
                print(f"editability: {v}", file=sys.stderr)
            print(f"editability: FAIL — {args.strudel} is a replay / not editable; "
                  f"no similarity computed (exit {EXIT_EDITABILITY_FAIL})", file=sys.stderr)
            sys.exit(EXIT_EDITABILITY_FAIL)
        _EDITABILITY_STAMP = fields
        log(f"editability: PASS (mode={fields.get('generation_mode')}, "
            f"{fields.get('editable_voice_count', 0)} editable voice(s))")

    # Per-stem comparison mode
    if args.stems:
        stem_pairs = {}

        if args.original_bass and args.rendered_bass:
            stem_pairs['bass'] = (args.original_bass, args.rendered_bass)
        if args.original_drums and args.rendered_drums:
            stem_pairs['drums'] = (args.original_drums, args.rendered_drums)
        if args.original_melodic and args.rendered_melodic:
            stem_pairs['melodic'] = (args.original_melodic, args.rendered_melodic)

        if not stem_pairs:
            print("Error: --stems requires at least one pair of stem files", file=sys.stderr)
            print("  Use --original-bass/--rendered-bass, --original-drums/--rendered-drums,", file=sys.stderr)
            print("  or --original-melodic/--rendered-melodic", file=sys.stderr)
            sys.exit(1)

        sections = load_sections_json(args.sections_json) if args.sections_json else []
        if sections:
            log(f"Loaded {len(sections)} sections from {args.sections_json}")
        results = compare_stems(
            stem_pairs, args.duration, args.window_size,
            synth_config_path=args.config, sections=sections,
        )

        if results is None:
            sys.exit(1)
        stamp_editability(results)  # spec 003 keys ride along on every write/print below
        if args.output:
            save_comparison_json(results, args.output)

        # Generate stem charts if output dir specified
        if args.output_dir:
            from pathlib import Path
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            generate_stem_comparison_charts(results, output_dir)

            # Save JSON results
            json_path = output_dir / "stem_comparison.json"
            stamp_editability(results)  # spec 003: generation_mode + editability at the top level
            with open(json_path, 'w') as f:
                json.dump(results, f, indent=2)
            log(f"Saved stem comparison results: {json_path}")

        if args.json:
            print(json.dumps(results, indent=2))
        else:
            # Print stem comparison summary
            print("\n" + "=" * 60)
            print("PER-STEM COMPARISON RESULTS")
            print("=" * 60)

            if 'aggregate' in results and 'per_stem' in results['aggregate']:
                for stem_name, metrics in results['aggregate']['per_stem'].items():
                    print(f"\n{stem_name.upper()}:")
                    print(f"  Overall:      {metrics['overall']*100:5.1f}%")
                    print(f"  Timbre:       {metrics['mfcc']*100:5.1f}%")
                    print(f"  Freq Balance: {metrics['freq_balance']*100:5.1f}%")
                    print(f"  Energy:       {metrics['energy']*100:5.1f}%")
                    if metrics.get('temporal') is not None:
                        print(f"  Temporal:     {metrics['temporal']*100:5.1f}%")

            if 'aggregate' in results and 'weighted_overall' in results['aggregate']:
                print(f"\nWEIGHTED OVERALL: {results['aggregate']['weighted_overall']*100:.1f}%")

            # Show worst sections
            worst = results.get('aggregate', {}).get('worst_sections', [])
            if worst:
                print(f"\nWORST SECTIONS (need improvement):")
                for w in worst[:5]:
                    issues_str = ', '.join(w.get('issues', [])[:2]) if w.get('issues') else 'low similarity'
                    print(f"  {w['stem']:8} {w['time_start']:4.0f}-{w['time_end']:4.0f}s: {w['similarity']*100:4.0f}% - {issues_str}")

            # Show section-aligned worst (when sections were provided)
            worst_sec = results.get('aggregate', {}).get('worst_by_section', [])
            if worst_sec:
                print(f"\nWORST SONG SECTIONS (musical structure):")
                for w in worst_sec[:5]:
                    issues_str = ', '.join(w.get('issues', [])[:2]) if w.get('issues') else 'low similarity'
                    chord = w.get('dominant_chord') or '?'
                    print(f"  S{w['section_idx']+1} {w['stem']:8} {w['time_start']:4.0f}-{w['time_end']:4.0f}s [{chord}]: "
                          f"{w['similarity']*100:4.0f}% - {issues_str}")

        sys.exit(0)

    # Single file comparison mode (original behavior)
    if not args.original or not args.rendered:
        parser.print_help()
        sys.exit(1)

    wanted = None
    try:
        wanted = compare_reuse.build(args.original, args.rendered, args.duration, args.control, args.config)
    except OSError:
        pass   # unreadable input: compare_audio reports it below exactly as before
    results = None
    reused = False
    if args.reuse_from and wanted:
        results, why = compare_reuse.try_reuse(args.reuse_from, wanted)
        reused = results is not None
        if reused:
            print(f"compare: REUSED the analysis in {args.reuse_from} ({why})", file=sys.stderr)
        else:
            print(f"compare: not reusing {args.reuse_from} ({why}); analysing", file=sys.stderr)
    if results is None:
        results = compare_audio(args.original, args.rendered, args.duration, args.config,
                                control_path=args.control)

    if results is None:
        sys.exit(1)
    if wanted:
        compare_reuse.stamp(results, wanted, reused_from=args.reuse_from if reused else None)
    if args.perceptual and not results['comparison'].get('render_empty'):
        import perceptual
        results['comparison']['perceptual'] = perceptual.compare(
            args.original, args.rendered, tempo=results['original']['rhythm']['tempo'],
            lag_s=results['comparison']['temporal']['lag_seconds'], duration=args.duration)
    stamp_editability(results)  # spec 003 keys ride along on every write/print below
    if args.output:
        save_comparison_json(results, args.output)

    # Generate chart if requested
    if args.chart:
        generate_comparison_chart(results, args.original, args.rendered, args.chart)

    if args.json:
        print(json.dumps(results, indent=2))
    elif not args.chart:
        print_report(results)


if __name__ == '__main__':
    main()
