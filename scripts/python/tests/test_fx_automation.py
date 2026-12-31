"""fx_automation.py: per-bar stem measurements on synthetic signals with a known sweep / reverb / echo, and the
generator writing the piece byte for byte as before when nothing moves."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import fx_automation as FX  # noqa: E402

SR = FX.SR
BPM = 120.0
BAR = int(SR * 240 / BPM)


def _noise(cutoffs: list[float | None]) -> np.ndarray:
    """One bar of white noise per entry, low-passed at it (None = silence)."""
    rng = np.random.default_rng(0)
    bars = []
    for cut in cutoffs:
        x = rng.standard_normal(BAR) * 0.2
        bars.append(np.zeros(BAR) if cut is None else sosfilt(butter(12, cut, fs=SR, output="sos"), x))
    return np.concatenate(bars).astype(np.float32)


def _state(tmp_path: Path, cutoffs, name="melodic"):
    sf.write(tmp_path / f"{name}.wav", _noise(cutoffs), SR)
    return FX.measure(tmp_path, BPM, len(cutoffs), tmp_path / "fx.json")[name]


def test_a_known_opening_sweep_is_followed_and_the_typical_bar_keeps_the_static_value(tmp_path):
    cuts = [2000] * 6 + [4000, 8000, 16000] + [2000] * 6
    bars = FX.lpf_bars(_state(tmp_path, cuts), 3000)
    assert bars[0] == bars[-2] == 3000
    assert bars[6] < bars[7] <= bars[8]          # opening, bar by bar (3-bar median on the edges)
    assert bars[7] == pytest.approx(3000 * 8 / 2, rel=0.15)


def test_a_darker_section_never_closes_the_filter_below_the_static_value(tmp_path):
    state = _state(tmp_path, [8000] * 6 + [2000] * 3)
    assert FX.lpf_bars(state, 6000) is None
    bars = FX.lpf_bars(_state(tmp_path, [8000] * 6 + [1000] * 3 + [16000] * 3), 6000)
    assert min(bars) == 6000 and max(bars) > 6000


def test_an_opened_bar_is_capped_at_the_top_of_the_scored_range(tmp_path):
    bars = FX.lpf_bars(_state(tmp_path, [3000] * 6 + [12000] * 3), 6000)
    assert bars[0] == 6000 and bars[7] == FX.MAX_HZ          # 6000 x 4


def test_nothing_moves_on_a_steady_or_silent_stem(tmp_path):
    assert FX.lpf_bars(_state(tmp_path, [5000] * 8), 6000) is None
    assert FX.lpf_bars(_state(tmp_path, [None] * 4), 6000) is None


def test_cache_is_reused_until_the_stem_changes(tmp_path):
    _state(tmp_path, [5000] * 4)
    cache = tmp_path / "fx.json"
    d = json.loads(cache.read_text())
    d["melodic"]["noise_oct"] = 99.0
    cache.write_text(json.dumps(d))
    assert FX.measure(tmp_path, BPM, 4, cache)["melodic"]["noise_oct"] == 99.0
    assert _state(tmp_path, [1000] * 4)["noise_oct"] != 99.0


def test_reverb_tail_is_measured(tmp_path):
    t60, rng = 0.8, np.random.default_rng(1)
    t = np.arange(BAR) / SR
    hit = rng.standard_normal(BAR) * 10 ** (-3 * t / t60)
    sf.write(tmp_path / "melodic.wav", (0.3 * np.tile(hit, 4)).astype(np.float32), SR)
    tails = FX.measure(tmp_path, BPM, 4)["melodic"]["tail_t60_s"]
    assert tails and float(np.median([v for _, v in tails])) == pytest.approx(t60, rel=0.15)


def test_an_echo_shows_at_its_lag(tmp_path):
    y = np.zeros(BAR * 8)
    rng = np.random.default_rng(2)
    burst = rng.standard_normal(600)
    lag = int(0.75 * 60 / BPM * SR)                          # 3/16
    for start in range(0, len(y) - BAR, int(BAR * 1.3)):     # sparse hits off any beat division
        for k in range(4):
            y[start + k * lag:start + k * lag + 600] += burst * 0.6 ** k
    sf.write(tmp_path / "melodic.wav", (0.2 * y).astype(np.float32), SR)
    ac = FX.measure(tmp_path, BPM, 8)["melodic"]["onset_autocorr"]
    assert max(ac, key=ac.get) == "3/16"


# ------------------------------------------------------------------------------------------- the generator
def _track(tmp_path: Path, cutoffs) -> Path:
    stems = tmp_path / "stems"
    stems.mkdir()
    for name in ("bass", "drums", "melodic"):
        sf.write(stems / f"{name}.wav", _noise(cutoffs), SR)
    for name, pitch in (("bass", 36), ("melodic", 69)):
        pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)
        inst = pretty_midi.Instrument(0)
        for i in range(len(cutoffs) * 4):
            inst.notes.append(pretty_midi.Note(90, pitch, i * 0.5, i * 0.5 + 0.4))
        pm.instruments.append(inst)
        pm.write(str(stems / f"{name}.mid"))
    return stems


def _generate(stems: Path, fx: str, *extra: str) -> str:
    out = stems / f"{fx}{len(extra)}.strudel"
    proc = subprocess.run([sys.executable, str(SCRIPTS / "generate_dynamic_strudel.py"), "--mode", "synth",
                           "--stems-dir", str(stems), "--pack-dir", str(stems), "--base-url", "http://localhost:5555/x",
                           "--bass-midi", str(stems / "bass.mid"), "--lead-midi", str(stems / "melodic.mid"),
                           "--bpm", "120", "--key", "C major", "--genre", "brazilian_funk", "--num-bars", "12",
                           "--fx-automation", fx, *extra, "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return out.read_text()


def test_generator_output_is_byte_identical_when_nothing_varies(tmp_path):
    stems = _track(tmp_path, [6000] * 12)
    assert _generate(stems, "auto") == _generate(stems, "off")


def test_generator_writes_the_opening_as_a_per_bar_pattern_on_the_lead(tmp_path):
    stems = _track(tmp_path, [3000] * 8 + [14000] * 4)
    auto, off = _generate(stems, "auto"), _generate(stems, "off")
    assert '.lpf("<' not in off and auto.count('.lpf("<') >= 1
    values = auto.split('.lpf("<')[1].split('>")')[0].split()
    assert len(values) == 12 and int(values[10]) > int(values[2])
    assert (stems / ".pipeline" / "fx_state.json").exists()


def test_the_filter_closes_only_when_asked(tmp_path):
    stems = _track(tmp_path, [14000] * 7 + [1500] * 5)
    assert _generate(stems, "auto") == _generate(stems, "off")
    closed = _generate(stems, "auto", "--fx-close", "auto")
    values = [int(v) for v in closed.split('.lpf("<')[1].split('>")')[0].split()]
    assert min(values) < max(values) == values[0]
