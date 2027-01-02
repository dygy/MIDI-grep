# @layer: unit
# @spec: 003-editable-strudel-generation
# @regression
"""A stem-built sample must play the written pitch (fix bass-sample-wrong-pitch).

Measured on SOLTEIRA: the bass a1 grain began with 0.15 s of the previous F1 (the transcribed onset led the stem's
pitch change), so every a1 strike of the piece sounded F1. Bass only: on the polyphonic lead pyin follows one voice
of a chord, then another (Regime CLT overall -0.006 with the cut on the lead too).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("librosa")
SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import pitched_grains as pg  # noqa: E402

SR = 44100


def _tone(midi: float, dur: float) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    f = pg.midi_to_hz(midi)
    return (0.6 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)).astype(np.float32)


def test_a_head_holding_the_previous_note_is_cut_from_the_grain() -> None:
    y = np.concatenate([_tone(29, 0.15), _tone(33, 0.5)])       # F1, then the written A1
    head = pg.foreign_head_s(y, SR, 33, pg.midi_to_hz(27), pg.midi_to_hz(38))
    assert head == pytest.approx(0.15, abs=0.05)
    grains = pg.extract_note_grains(y, SR, [pg.Note(0.0, len(y) / SR, 33)], pg.midi_to_hz(27), pg.midi_to_hz(38),
                                    monophonic=True)
    assert len(grains) == 1
    assert grains[0].onset_s == pytest.approx(head)
    assert grains[0].duration_s == pytest.approx(len(y) / SR - head, abs=1e-3)


def test_a_pitch_drop_into_the_note_is_its_own_attack() -> None:
    """An 808 that falls onto its pitch moves all the way: nothing to cut."""
    n = int(0.15 * SR)
    midi = np.linspace(40, 33, n)
    phase = 2 * np.pi * np.cumsum(pg.midi_to_hz(midi)) / SR
    y = np.concatenate([0.6 * np.sin(phase), 0.6 * np.sin(phase[-1] + 2 * np.pi * pg.midi_to_hz(33)
                                                             * np.arange(1, int(0.5 * SR)) / SR)]).astype(np.float32)
    assert pg.foreign_head_s(y, SR, 33, pg.midi_to_hz(27), pg.midi_to_hz(43)) == 0.0


def test_a_clean_note_keeps_its_whole_grain() -> None:
    assert pg.foreign_head_s(_tone(33, 0.5), SR, 33, pg.midi_to_hz(27), pg.midi_to_hz(38)) == 0.0


def test_a_polyphonic_part_is_never_cut() -> None:
    y = np.concatenate([_tone(29, 0.15), _tone(33, 0.5)])
    grains = pg.extract_note_grains(y, SR, [pg.Note(0.0, len(y) / SR, 33)], pg.midi_to_hz(27), pg.midi_to_hz(38))
    assert [g.onset_s for g in grains] == [0.0]
