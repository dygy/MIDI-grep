"""Several takes per sampled pitch (pitched_grains.select_variants, multisample.choose): one pitch whose sound changes
through the song keeps a take of each, and each written note plays the take closest to the stem there."""
import json

import numpy as np
import soundfile as sf

import build_instruments as BI
import multisample as MT
import pitched_grains as PG

SR = 22050
HZ = 220.0           # a3
NOTE = 57


def tone(partials, seconds=0.5, amp=0.5):
    t = np.arange(int(SR * seconds)) / SR
    y = sum(a * np.sin(2 * np.pi * HZ * h * t) for h, a in partials.items())
    return (amp * y / np.max(np.abs(y))).astype(np.float32)


DARK = {1: 1.0, 2: 0.2}
BRIGHT = {1: 1.0, 5: 0.9, 7: 0.8, 9: 0.6}


def grain(y, onset):
    return PG.Grain(y, NOTE, NOTE, "pyin", 1.0, onset, len(y) / SR, False, PG._rms(y), y.copy(), SR)


def grains():
    return [grain(tone(DARK, amp=0.5), i) for i in range(8)] + [grain(tone(BRIGHT, amp=0.2), 8 + i) for i in range(8)]


def test_a_pitch_with_two_sounds_keeps_a_take_of_the_other_one_at_the_main_level():
    gs = grains()
    takes = PG.select_variants(gs, {NOTE: gs[0]}, target_len_s=0.4)
    assert list(takes) == [NOTE] and len(takes[NOTE]) >= 1
    other = [g for g in takes[NOTE] if g.onset_s >= 8]
    assert other, "the bright sound has its own take"
    assert abs(PG.level_over(other[0], 0.5) - PG.level_over(gs[0], 0.5)) < 0.02


def test_one_sound_or_few_grains_means_no_take():
    gs = [grain(tone(DARK), i) for i in range(7)]
    assert PG.select_variants(gs, {NOTE: gs[0]}, target_len_s=0.4) == {}


def _pack(tmp_path):
    sf.write(tmp_path / "dark.wav", tone(DARK), SR)
    sf.write(tmp_path / "bright.wav", tone(BRIGHT), SR)
    (tmp_path / "samples.json").write_text(json.dumps({"_base": "http://x/", "lead": {"a3": ["dark.wav", "bright.wav"]}}))
    return tmp_path / "samples.json"


def test_each_note_plays_the_take_closest_to_the_stem(tmp_path):
    takes = MT.Takes(_pack(tmp_path), "lead")
    # 120 bpm: a bar is 2 s; four notes of a quarter bar - dark, bright, dark, rest
    stem = np.concatenate([tone(DARK), tone(BRIGHT), tone(DARK), np.zeros(int(SR * 0.5))])
    out = MT.choose(stem, SR, 120.0, takes, {"lead": ["a3 a3 a3 ~"]})
    assert out == {"lead": ["0 1 0 ~"]}


def test_nothing_is_written_when_every_note_plays_the_main_sample(tmp_path):
    takes = MT.Takes(_pack(tmp_path), "lead")
    assert MT.choose(np.tile(tone(DARK), 4), SR, 120.0, takes, {"lead": ["a3 a3 a3 a3"]}) is None


def test_the_manifest_lists_the_takes_after_the_main_sample(tmp_path):
    model = tmp_path / "m"
    (model / "pitched").mkdir(parents=True)
    sf.write(model / "pitched" / "a3.wav", tone(DARK), SR)
    sf.write(model / "pitched" / "a3_v1.wav", tone({1: 1.0, 2: 0.6, 3: 0.4}), SR)
    (model / "metadata.json").write_text(json.dumps({
        "name": "x_lead", "pitched_map": {"a3": "pitched/a3.wav"}, "pitch_range_hz": [110.0, 440.0],
        "variants_map": {"a3": ["pitched/a3_v1.wav"]}}))
    kit = tmp_path / "kit"
    kit.mkdir()
    for s in BI.KIT_SOUNDS:
        sf.write(kit / f"{s}.wav", tone(DARK, 0.1), SR)
    man = BI.build_instruments([model], kit, tmp_path / "out", "http://x/")
    assert man.instruments["x_lead"]["a3"] == ["x_lead/a3.wav", "x_lead/a3_v1.wav"]
