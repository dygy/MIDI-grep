#!/usr/bin/env python3
"""Stage-1 separation with BS-RoFormer SW, opt-in via MIDIGREP_SEPARATOR=roformer-sw (Demucs stays the default).

Same arguments, output files and invariants as separate.py (lossless float32, sample-aligned, unity sum); the
6 model stems map to ours as melodic = guitar + piano + other. The model runs in roformer_worker.py in its own
venv (requirements-roformer.txt; MIDIGREP_ROFORMER_PYTHON overrides the interpreter). --quality does not apply.

separate.py is deliberately untouched: its content keys the Demucs stem cache (internal/cache/cache.go).

Measured 2026-12-30 on 5 tracks: cleaner stems than Demucs on synthetic ground truth, but the full pipeline did
not score better (4 tracks mostly lower, one failed) - hence not the default.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import separate as S  # noqa: E402

WORKER = Path(__file__).with_name('roformer_worker.py')


def roformer_python():
    default = Path(__file__).parent / '.venv-roformer' / 'bin' / 'python'
    python = os.environ.get('MIDIGREP_ROFORMER_PYTHON') or str(default)
    if not os.path.exists(python):
        raise RuntimeError(f'roformer-sw needs its own venv: {python} is missing '
                           '(see scripts/python/requirements-roformer.txt)')
    return python


def _apply_roformer(wav):
    """Run the worker over a (2, N) float32 array; returns the model's raw stems."""
    python = roformer_python()
    with tempfile.TemporaryDirectory() as tmp:
        mix, out = os.path.join(tmp, 'mix.npy'), os.path.join(tmp, 'stems.npz')
        np.save(mix, wav)
        proc = subprocess.run([python, str(WORKER), mix, out], stdout=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f'roformer_worker.py exited {proc.returncode}')
        with np.load(out) as data:
            return {name: data[name] for name in data.files}


def separate_roformer(wav, apply_fn=None):
    """separate.separate_waveform's contract: {'vocals','drums','bass','melodic'} summing to `wav`."""
    raw = (apply_fn or _apply_roformer)(wav)
    vocals = raw['vocals']
    melodic = sum(raw[k] for k in ('other', 'guitar', 'piano') if k in raw)
    out = S.mixture_consistency({'drums': raw['drums'], 'bass': raw['bass'], 'melodic': melodic}, wav - vocals)
    out['vocals'] = vocals.astype(np.float32)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('input_audio')
    parser.add_argument('output_dir')
    parser.add_argument('--mode', choices=['piano', 'drums', 'full'], default='piano')
    parser.add_argument('--quality', choices=sorted(S.PRESETS), default='normal', help='ignored')
    parser.add_argument('--prefix', default='')
    args = parser.parse_args()
    print('Separating with BS-RoFormer SW (lossless float32 wav, unity-sum)')
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        stems = separate_roformer(S.decode_audio(args.input_audio))

        def out(name):
            return os.path.join(args.output_dir, f'{args.prefix + "_" if args.prefix else ""}{name}.wav')

        if args.mode == 'piano':
            instrumental = stems['drums'] + stems['bass'] + stems['melodic']
            print(f"Piano/instrumental stem saved to: {S.write_stem(out('piano'), instrumental)}")
        elif args.mode == 'drums':
            print(f"Drums stem saved to: {S.write_stem(out('drums'), stems['drums'])}")
        else:
            for name in ('melodic', 'bass', 'drums', 'vocals'):
                print(f"{name.capitalize()} stem saved to: {S.write_stem(out(name), stems[name])}")
    except Exception as e:  # noqa: BLE001 - CLI boundary, report and exit non-zero
        print(f"Error: Stem separation failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
