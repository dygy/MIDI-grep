#!/usr/bin/env python3
"""Which drum machine the synth piece plays: measured, not the palette's first name.

The synth palette put RolandTR808 under every brazilian_funk track. A tuned 808 under a track whose kick is another
sound costs several points, and no spectrum shortcut predicted the winner (Tatuagem: TR909 / MPC60 matched the drums
stem's bands and scored 0.13-0.16 lower, LinnDrum +0.019). So auto-calibrate renders BEST once per drum machine that
has a recorded kick (data/drum_shots: the kick is tuned against that machine) and keeps another one only when the score
says so beyond the render noise.

    drum_bank_trial.py candidates --genre G          the other machines, one per line
    drum_bank_trial.py better --best a.json --cand b.json     exit 0 = keep the candidate, 1 = keep BEST
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drum_pitch as DP  # noqa: E402
from sound_selector import pick_palette_sound  # noqa: E402

THRESHOLDS = Path(__file__).resolve().parents[2] / "eval" / "thresholds.yaml"


def candidates(genre: str, shots_dir: Path = DP.SHOTS_DIR) -> list[str]:
    """Machines with a recorded kick, without the one the generator plays by default."""
    default = pick_palette_sound(genre, "drums")
    return sorted(b for p in shots_dir.glob("*_bd.wav") if (b := p.name.removesuffix("_bd.wav")) != default)


def better(best: dict, cand: dict, noise: float) -> bool:
    """The candidate gains more than the noise overall and does not lose more than it section-aware."""
    b, c = best["comparison"], cand["comparison"]
    return (c["overall_similarity"] > b["overall_similarity"] + noise
            and c["section_aware_similarity"] >= b["section_aware_similarity"] - noise)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("candidates").add_argument("--genre", required=True)
    b = sub.add_parser("better")
    b.add_argument("--best", type=Path, required=True)
    b.add_argument("--cand", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "candidates":
        print("\n".join(candidates(a.genre)))
        return 0
    noise = float(yaml.safe_load(THRESHOLDS.read_text())["calibration_noise"])
    return 0 if better(json.loads(a.best.read_text()), json.loads(a.cand.read_text()), noise) else 1


if __name__ == "__main__":
    sys.exit(main())
