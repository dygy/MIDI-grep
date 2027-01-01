# @layer: unit
# @regression
"""Warm start from track features (knob_model) instead of one neighbour's knobs.

Defect: the only start for a new track was the nearest recorded track's best, copied whole - one odd best (hat_gain 2.5,
sub_gain 0.15) became cal1 (BibiBabydoll synth: promised 0.762, cal1 0.687).
"""
from __future__ import annotations

import pytest

import knob_model as KM
from test_calibration_memory import BANDS, GENRE, db, row  # noqa: F401  (db is a fixture)


def _tracks(M, n):
    """n recorded tracks; 't0' is the nearest by bpm/key/bands and carries an outlier best."""
    rows = []
    for i in range(n):
        sg = 1.9 if i == 0 else 0.4 + 0.1 * i
        r = row(M, track=f"t{i}", run=f"r{i}", kind="best", knobs=f"1.3 {sg:.2f} {0.5 + 0.1 * i:.2f} {4000 + 500 * i} 0 0.8 400 450 1",
                bpm=130.0 + i, overall=0.80 + 0.01 * i)
        r["centroid_orig"] = 1200.0 + 50 * i
        rows.append(r)
    M.write_rows(rows)


def _start(M, **kw):
    return M.warm_start("new", "synth", GENRE, 130.0, "C# minor", 81, orig_bands=BANDS, centroid=1200.0, current_code="old", **kw)


def test_model_start_takes_the_median_of_the_five_nearest_not_one_outlier(db):
    _tracks(db, 7)
    w = _start(db)
    assert w["source"] == "model"
    k = db.parse_knobs(w["knobs"])
    assert k["sub_gain"] == pytest.approx(0.7)               # median of 1.9, 0.5, 0.6, 0.7, 0.8 - not the nearest track's 1.9
    assert k["lead_lpf"] == pytest.approx(5000)
    assert k["bass_lpf"] == k["lead_hpf"] == k["kick_boom"] == 0   # re-derived by the loop, as for a neighbour
    assert k["sub_up"] == 1                                   # predicted: the recorded bests all play the split there
    assert w["promise"] == pytest.approx(0.82)


def test_sample_instrument_keeps_the_neighbour_start(db):
    rows = []
    for i in range(KM.K + 1):
        r = row(db, track=f"s{i}", mode="sample-instrument", run=f"s{i}", kind="best")
        r["centroid_orig"] = 1200.0
        rows.append(r)
    db.write_rows(rows)
    w = db.warm_start("new", "sample-instrument", GENRE, 130.0, "C# minor", 81, orig_bands=BANDS, centroid=1200.0, current_code="old")
    assert w["source"] == "neighbour"                          # the model lost 0.010 on Enter there (knob_model doc)


def test_model_off_flag_and_small_pool_keep_the_neighbour_start(db, monkeypatch):
    _tracks(db, KM.K - 1)
    assert _start(db)["source"] == "neighbour"
    _tracks(db, KM.K + 1)
    assert _start(db)["source"] == "model"
    monkeypatch.setenv("MIDIGREP_WARM_MODEL", "0")
    assert _start(db)["source"] == "neighbour"


def test_own_history_stays_first_and_own_trials_never_feed_the_model(db):
    _tracks(db, 4)
    trial = row(db, track="new ~trial 150-BPM", run="rt", kind="best", bpm=150.0)
    trial["centroid_orig"] = 1200.0
    db.write_rows([trial])
    assert _start(db)["source"] == "neighbour"               # the trial is not a fifth track
    own = row(db, track="new", run="ro", kind="best", bpm=130.0)
    db.write_rows([own])
    assert _start(db)["source"] == "track"


def test_features_fold_the_tempo_and_refuse_missing_data():
    assert KM.features(75.0, BANDS, 1000.0) == KM.features(150.0, BANDS, 1000.0)
    assert KM.features(130.0, {}, 1000.0) is None
    assert KM.features(130.0, BANDS, 0.0) is None
