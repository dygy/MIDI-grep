"""A pitch struck again under louder material keeps its rhythm (``melodic_shape.pitch_reattacks``), and a lead note
shorter than its grain is not looped."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bass_shape as BS  # noqa: E402
import melodic_shape as MS  # noqa: E402

STEP = 0.125
HOP = STEP / 8
D6 = 86


def _evidence(levels: list[float], pitch: int = D6) -> SimpleNamespace:
    """Evidence whose ``pitch`` band holds one level per eighth of a step; every other band is quiet."""
    band = np.full((MS.BAND_N, len(levels)), -60.0)
    band[pitch - MS.BAND_LO] = levels
    return SimpleNamespace(band_db=band, chroma_hop_s=HOP)


def _pulses(n_steps: int, struck_at: set[int]) -> list[float]:
    """A held tone that dips to silence before each step in ``struck_at``."""
    out = [-6.0] * (n_steps * 8)
    for s in struck_at:
        for k in range(max(0, s * 8 - 3), s * 8):
            out[k] = -30.0
    return out


def _events(n: int) -> list[MS.Event]:
    return [MS.Event(s, "d6") for s in range(n)]


def test_a_restruck_pitch_is_an_attack_only_where_the_transcriber_starts_it_too():
    ev = _evidence(_pulses(16, {4, 8}))
    struck = {(s, D6 % 12) for s in (4, 6)}
    assert MS.pitch_reattacks(_events(16), ev, STEP, struck) == {4}      # 8: no transcribed start; 6: no dip


def test_the_rise_a_restrike_needs_is_the_tracks_own_split_not_a_fixed_level():
    """A held tone under louder material ripples by more than 6 dB all the time (6 dB passed 66-90 % of all written
    triggers); only the rises that stand apart from the track's own ripple are strikes."""
    levels = _pulses(16, {4, 8})
    for s in (2, 6, 10, 12, 14):                       # an 8 dB ripple: not a strike
        for k in range(s * 8 - 3, s * 8):
            levels[k] = -14.0
    struck = {(s, D6 % 12) for s in range(16)}
    assert MS.pitch_reattacks(_events(16), _evidence(levels), STEP, struck) == {4, 8}


def test_no_transcription_or_no_band_evidence_means_no_reattack():
    ev = _evidence(_pulses(16, {4}))
    assert MS.pitch_reattacks(_events(16), ev, STEP, None) == set()
    assert MS.pitch_reattacks(_events(16), SimpleNamespace(), STEP, {(4, 2)}) == set()


def test_grain_seconds_follows_the_nearest_key_and_its_speed(tmp_path: Path):
    sf.write(tmp_path / "c4.wav", np.zeros(22050), 22050)
    (tmp_path / "samples.json").write_text('{"lead": {"c4": "c4.wav"}}')
    got = BS.grain_seconds(tmp_path / "samples.json", "lead", [60, 72])
    assert got == {60: 1.0, 72: 0.5}
