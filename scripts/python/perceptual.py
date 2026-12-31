#!/usr/bin/env python3
"""Learned-embedding similarity of a render to its original: ``comparison.perceptual``. REPORTED ONLY - it is not part
of ``overall_similarity`` or the gate (the owner decides that).

Why: the owner did not recognise a song at 0.85. On 9 tracks x 2 modes (2026-12-31) the score told every render's song
from the other songs, but a render with the WRONG MELODY (its own drums and bass + another track's lead stem) kept
0.69-0.74 of the score's own-vs-other-song gap; MERT kept 0.35-0.43 of its own. CLAP ranked only 1 of 9 synth renders
first, chroma separated weakly.

Measure: MERT-v1-95M hidden layer 6 (the middle one; layers 3-6 behaved alike), windows of 4 bars of the original, the
render shifted by the compare's lag, mean over 0.5 s blocks of the cosine after subtracting ``data/mert_center.json``
(the mean block of the originals it was measured on - without it every pair of songs sits near 0.7). ``raw`` is the same
cosine without centring.

The model is never downloaded during a compare: ``perceptual.py fetch`` once per machine (~380 MB). A missing model is
recorded as ``{"error": ...}``; nothing else changes.

Usage:
  perceptual.py fetch
  perceptual.py center <original.wav>...            rewrite data/mert_center.json (tempo = beat tracker's)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import compare_cache

MODEL = "m-a-p/MERT-v1-95M"
REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"      # pinned: the model ships its own code
WEIGHTS_SHA256 = "a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd"
LAYER = 6
SR = 24000
WINDOW_BARS = 4
CENTER = Path(__file__).resolve().parent / "data" / "mert_center.json"


def _snapshot(local_only: bool = True) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL, revision=REVISION, local_files_only=local_only,
                                  allow_patterns=["*.py", "*.json", "pytorch_model.bin"]))


class Mert:
    """``embed(window at SR) -> (blocks of 0.5 s, 768)`` from hidden layer ``LAYER``."""

    def __init__(self):
        import torch
        from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor
        d = _snapshot()
        weights = d / "pytorch_model.bin"
        # transformers >= 5 refuses to torch.load a .bin on torch < 2.6; loading it ourselves is safe only for the
        # exact pinned file
        if compare_cache.file_digest(weights) != WEIGHTS_SHA256:
            raise ValueError(f"{weights} is not the pinned MERT checkpoint")
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        # it predates torch's weight_norm parametrization: unrenamed, the positional convolution stays random
        for old, new in (("weight_g", "original0"), ("weight_v", "original1")):
            sd[f"encoder.pos_conv_embed.conv.parametrizations.weight.{new}"] = sd.pop(
                f"encoder.pos_conv_embed.conv.{old}")
        model = AutoModel.from_config(AutoConfig.from_pretrained(d, trust_remote_code=True), trust_remote_code=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f"MERT weights do not fit the model: missing {missing}, unexpected {unexpected}")
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = model.eval().to(self.device)
        self.features = Wav2Vec2FeatureExtractor.from_pretrained(d)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        x = self.features(y, sampling_rate=SR, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            h = self.model(**x, output_hidden_states=True).hidden_states[LAYER][0].float().cpu().numpy()
        blocks = max(1, int(round(len(y) / SR / 0.5)))
        return np.stack([c.mean(0) for c in np.array_split(h, blocks)])


def windows(y: np.ndarray, sr: int, window_s: float, lag_s: float = 0.0) -> dict[int, np.ndarray]:
    """Window ``k`` of the ORIGINAL's grid cut from ``y``. ``lag_s`` > 0: original time t is time t - lag_s here
    (``comparison.temporal.lag_seconds``)."""
    n = int(round(window_s * sr))
    out, k = {}, 0
    while (start := int(round((k * window_s - lag_s) * sr))) + n <= len(y):
        if start >= 0:
            out[k] = y[start:start + n]
        k += 1
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def score(orig: dict[int, np.ndarray], rend: dict[int, np.ndarray], center: np.ndarray | None) -> dict:
    common = sorted(set(orig) & set(rend))
    if not common:
        raise ValueError("no window common to the original and the render")
    a, b = np.concatenate([orig[k] for k in common]), np.concatenate([rend[k] for k in common])
    mu = 0.0 if center is None else np.asarray(center, dtype=np.float32)
    cos = lambda m: float((_unit(a - m) * _unit(b - m)).sum(-1).mean())
    return {"similarity": cos(mu), "raw": cos(0.0), "windows": len(common)}


def similarity(original: np.ndarray, rendered: np.ndarray, sr: int, window_s: float, lag_s: float, embed,
               center: np.ndarray | None) -> dict:
    return score({k: embed(w) for k, w in windows(original, sr, window_s).items()},
                 {k: embed(w) for k, w in windows(rendered, sr, window_s, lag_s).items()}, center)


def _load(path, duration):
    import librosa
    return librosa.load(str(path), sr=SR, mono=True, duration=duration)[0]


def compare(original, rendered, *, tempo: float, lag_s: float, duration: float | None) -> dict:
    """The ``comparison.perceptual`` record of one compare. Never raises: a failure is ``{"error": ...}``."""
    try:
        if not np.isfinite(tempo) or tempo <= 0:
            raise ValueError(f"no usable tempo ({tempo}) to cut bars with")
        window_s = WINDOW_BARS * 4 * 60.0 / tempo
        model = Mert()
        def reference():
            return {k: model(w) for k, w in windows(_load(original, duration), SR, window_s).items()}
        orig = compare_cache.get_or_compute(
            {"kind": "perceptual-orig", "sha": compare_cache.file_digest(original), "duration": duration,
             "window_s": window_s, "revision": REVISION, "layer": LAYER,
             "code": compare_cache.file_digest(__file__)}, reference)
        rend = {k: model(w) for k, w in windows(_load(rendered, duration), SR, window_s, lag_s).items()}
        center = json.loads(CENTER.read_text())["center"]
        return {"model": MODEL, "layer": LAYER, "window_s": window_s, **score(orig, rend, center)}
    except Exception as e:  # reported-only measure: it must never fail a compare
        print(f"perceptual: not measured ({type(e).__name__}: {e})", file=sys.stderr)
        return {"error": f"{type(e).__name__}: {e}"}


def write_center(originals: list[Path], out: Path = CENTER) -> None:
    import librosa
    model, total, count = Mert(), 0.0, 0
    for p in originals:
        y = _load(p, None)
        tempo = float(np.atleast_1d(librosa.feature.tempo(y=y, sr=SR))[0])
        for w in windows(y, SR, WINDOW_BARS * 4 * 60.0 / tempo).values():
            e = model(w)
            total, count = total + e.sum(0), count + len(e)
    out.write_text(json.dumps({"model": MODEL, "revision": REVISION, "layer": LAYER, "blocks": count,
                               "sources": [p.parent.name for p in originals],
                               "center": [round(float(v), 6) for v in total / count]},
                              ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    c = sub.add_parser("center")
    c.add_argument("originals", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(_snapshot(local_only=False))
    else:
        write_center(a.originals)
    return 0


if __name__ == "__main__":
    sys.exit(main())
