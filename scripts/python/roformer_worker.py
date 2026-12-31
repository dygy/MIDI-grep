#!/usr/bin/env python3
"""BS-RoFormer SW (6 stems) worker of separate_roformer.py.

Runs in its OWN venv (requirements-roformer.txt): audio-separator needs numpy >= 2 and torch >= 2.13, which
the pipeline venv (basic-pitch / TensorFlow 2.15, numpy < 2) cannot hold. Reads a float32 (2, N) array from
<in.npy> and writes the model's raw stems {vocals, drums, bass, guitar, piano, other} to <out.npz>.

The model is called through its demix step, not Separator.separate(): the latter peak-normalises the mix and
every stem, which would break the unity gain the stems must keep.
"""
import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

MODEL = "BS-Roformer-SW.ckpt"
INPUT_PEAK = 0.9   # audio-separator's own input ceiling (normalization_threshold); undone after demix


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mix_npy")
    ap.add_argument("out_npz")
    args = ap.parse_args()

    from audio_separator.separator import Separator

    models = os.environ.get("MIDIGREP_ROFORMER_MODELS") or str(Path.home() / ".cache" / "audio-separator")
    wav = np.load(args.mix_npy)
    peak = float(np.abs(wav).max())
    gain = INPUT_PEAK / peak if peak > INPUT_PEAK else 1.0
    with tempfile.TemporaryDirectory() as tmp:
        sep = Separator(model_file_dir=models, output_dir=tmp)
        sep.load_model(MODEL)
        out = sep.model_instance.demix(mix=(wav * gain).astype(np.float32), override_model_segment_size=False)
    stems = {name.lower(): np.asarray(v, dtype=np.float32)[:, : wav.shape[1]] / gain for name, v in out.items()}
    np.savez(args.out_npz, **stems)


if __name__ == "__main__":
    main()
