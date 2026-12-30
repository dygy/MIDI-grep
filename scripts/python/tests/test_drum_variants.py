# @layer: integration
# @spec: 003-editable-strudel-generation
# @regression
"""A kick that changes by section gets several one-shots, and each hit plays the one it sounds like (`sample-floor2`).

One `bd.wav` cannot be a kick whose pitch and timbre change through the song: Sem Aliança no Dedo's sections sit at
44 and 53 Hz (render drums chroma -0.05 in whole sections), VEM CÁ, Dumb Blond Bitches likewise. Single renders with
K kick one-shots: Sem 0.837 -> 0.862, VEM CÁ 0.849 -> 0.875, Dumb 0.870 -> 0.891.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_instruments as BI  # noqa: E402
import drum_oneshots as DO  # noqa: E402
import generate_hybrid_strudel as H  # noqa: E402

SR = 22050
LOW, HIGH = 45.0, 90.0


def _kick(f: float, n: float = 0.25) -> np.ndarray:
    t = np.arange(int(n * SR)) / SR
    return (0.8 * np.sin(2 * np.pi * f * t) * np.exp(-t * 10)).astype(np.float32)


def _stem(tones: list[float]):
    y = np.zeros(int(SR * (len(tones) * 0.5 + 1)), dtype=np.float32)
    hits = []
    for i, f in enumerate(tones):
        t = 0.2 + i * 0.5
        x = _kick(f)
        y[int(t * SR): int(t * SR) + len(x)] += x
        hits.append({"time": t, "type": "bd", "strength": 0.8})
    return y, hits


TONES = [LOW] * 12 + [HIGH] * 8 + [LOW] * 4


def test_two_kick_sounds_become_two_one_shots_and_every_hit_takes_its_own():
    y, hits = _stem(TONES)
    shots = DO.cut_variants(y, SR, hits, "bd")
    assert len(shots) == 2, len(shots)
    got = DO.assign_variants(y, SR, hits, "bd", shots)
    by_tone = {f: {got[h["time"]] for h, g in zip(hits, TONES) if g == f} for f in (LOW, HIGH)}
    assert len(by_tone[LOW]) == 1 and len(by_tone[HIGH]) == 1 and by_tone[LOW] != by_tone[HIGH], by_tone


def test_a_sound_heard_fewer_than_four_times_gets_no_one_shot_of_its_own():
    y, hits = _stem([LOW] * 12 + [HIGH] * 3)
    assert DO.cut_variants(y, SR, hits, "bd") == []


def test_one_kick_sound_keeps_the_single_one_shot():
    y, hits = _stem([LOW] * 16)
    assert DO.cut_variants(y, SR, hits, "bd") == []


def test_the_manifest_lists_the_variants_under_the_class(tmp_path):
    kit = tmp_path / "drums"
    kit.mkdir()
    for n in ("bd", "sd", "hh", "oh", "bd_v0", "bd_v1"):
        sf.write(str(kit / f"{n}.wav"), _kick(LOW), SR)
    (kit / "variants.json").write_text(json.dumps({"bd": ["bd_v0.wav", "bd_v1.wav"]}))
    m = BI.build_instruments([], kit, tmp_path / "out", "http://x/", verify=False)
    assert m.kit["bd"] == ["kit/bd_v0.wav", "kit/bd_v1.wav"] and m.kit["sd"] == ["kit/sd.wav"]
    assert all((tmp_path / "out" / p).is_file() for p in m.kit["bd"])


def test_the_pattern_names_the_variant_of_each_hit(tmp_path):
    hits = [{"time": i * 0.5, "type": "bd", "strength": 1.0} for i in range(4)]
    j = tmp_path / "hits.json"
    j.write_text(json.dumps({"hits": hits}))
    lines = H.build_detected_drums(j, 120.0, 1, variants={"bd": {0.0: 0, 0.5: 1, 1.0: 1, 1.5: 0}})
    assert 's("bd ~ ~ ~ bd:1 ~ ~ ~ bd:1 ~ ~ ~ bd ~ ~ ~")' in lines[0], lines[0]
