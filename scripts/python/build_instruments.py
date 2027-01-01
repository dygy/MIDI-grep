#!/usr/bin/env python3
"""Assemble a hosted, note-keyed Strudel instrument manifest from granular model dirs.

``midi-grep generative train <stem.wav> --name <n> --mode granular`` leaves
``models/<n>/pitched/*.wav`` + ``metadata.json``. Strudel's ``samples()`` needs those wavs laid out
under one hosted base with a ``samples.json`` that maps NOTE NAMES to files. This script does that
step, so a new track does not need the hand-built ``models/regime_instruments/r2/samples.json``.

Output layout (``--out``)::

    <out>/<name>/<note>.wav      pitched notes ('#' written as '_sharp_': d#1 -> d_sharp_1.wav)
    <out>/kit/{bd,sd,hh,oh}.wav  drum one-shots copied from the sample pack's ``drums/``
    <out>/samples.json           {"_base": "<base-url>/", "<name>": {"d#1": "<name>/d_sharp_1.wav"},
                                  "bd": ["kit/bd.wav"], ...}

Note names come from the model itself, never from a fixed octave table:

* current trainer output has ``metadata.pitched_map`` (``{"e1": "pitched/e1.wav"}``) -> used as is;
* legacy output has ``pitched/<pitchclass>.wav`` (``c``, ``cs``, ... ``as``, ``b``) and per-grain
  ``midi_note``: the note of a pitch-class file is the MEDIAN ``midi_note`` of the grains in that
  pitch class.

``samples()`` only accepts array-valued entries or note->file dicts, and resolves ``_base`` by raw
concatenation, so ``_base`` is absolute and ends in ``/`` and the kit entries are one-element lists.

Usage::

    build_instruments.py --models models/<slug>_bass models/<slug>_lead \\
        --kit <pack>/drums --out <pack>/instruments --base-url https://host/<slug>/instruments/
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from pitched_grains import (VERIFY_OCTAVE_MARGIN_ST, VERIFY_TOLERANCE_ST, _note_midi as _pg_note_midi, assess, coverage,
                            is_silent, midi_to_hz, read_midi_notes, stem_sounding_rms, verify_samples)

# Chromatic names; the 'c#' spelling is what Strudel and models/regime_instruments/r2/samples.json use.
NOTE_NAMES: tuple[str, ...] = ("c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b")
# Pitch-class file stems written by the legacy trainer (rave/trainer.py ``NN``): 's' means sharp.
PITCH_CLASS_FILES: dict[str, int] = {n.replace("#", "s"): i for i, n in enumerate(NOTE_NAMES)}
# Strudel drum names the generator addresses; the sample pack's drums/ dir holds one wav for each.
KIT_SOUNDS: tuple[str, ...] = ("bd", "sd", "hh", "oh")


class Grain(BaseModel):
    """One grain row of a model's metadata.json (only the field this script needs)."""

    midi_note: int


class ModelMetadata(BaseModel):
    """Subset of a granular model's metadata.json."""

    name: str | None = None
    pitched_map: dict[str, str] | None = None
    midi_path: str | None = None
    sample_rate: int | None = None
    pitch_range_hz: list[float] | None = None   # register the trainer searched (note-aligned models)
    source_audio: str | None = None             # the stem the grains were cut from
    sounding_rms: float | None = None           # that stem's sounding frame-RMS level (trainer; older models: re-measured)
    grains: list[Grain] = Field(default_factory=list)
    variants_map: dict[str, list[str]] = Field(default_factory=dict)   # note -> further takes of that pitch


class InstrumentManifest(BaseModel):
    """The in-memory form of instruments/samples.json."""

    base: str
    instruments: dict[str, dict[str, str | list[str]]]
    kit: dict[str, list[str]]

    def to_json_dict(self) -> dict[str, object]:
        """Serialise in the exact shape Strudel's ``samples(jsonUrl)`` expects."""
        out: dict[str, object] = {"_base": self.base}
        out.update(self.instruments)
        out.update(self.kit)
        return out


def midi_to_note(midi: int) -> str:
    """MIDI number -> Strudel note name (60 -> 'c4', 39 -> 'd#2')."""
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def note_filename(note: str) -> str:
    """Note name -> wav filename ('d#1' -> 'd_sharp_1.wav')."""
    return note.replace("#", "_sharp_") + ".wav"


def normalize_base_url(base_url: str) -> str:
    """Require an absolute URL and make it end in '/' (samples() concatenates raw)."""
    if "://" not in base_url:
        raise ValueError(f"--base-url must be absolute (http[s]://...), got {base_url!r}")
    return base_url if base_url.endswith("/") else base_url + "/"


def load_metadata(model_dir: Path) -> ModelMetadata:
    """Read and validate ``<model_dir>/metadata.json``."""
    meta_path = model_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"model {model_dir} has no metadata.json")
    return ModelMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))


def resolve_notes(model_dir: Path, meta: ModelMetadata) -> dict[str, Path]:
    """Return ``{note name: source wav}`` for one model, ordered by pitch."""
    notes: dict[str, Path] = {}
    if meta.pitched_map:
        for note, rel in meta.pitched_map.items():
            src = model_dir / rel
            if not src.is_file():
                raise FileNotFoundError(f"model {model_dir}: pitched_map names {note!r} -> {rel} but the file is missing")
            notes[note] = src
    else:
        pitched = model_dir / "pitched"
        wavs = sorted(pitched.glob("*.wav")) if pitched.is_dir() else []
        if not wavs:
            raise FileNotFoundError(f"model {model_dir} has no pitched/*.wav (train it with --mode granular)")
        by_pc: dict[int, list[int]] = {}
        for grain in meta.grains:
            by_pc.setdefault(grain.midi_note % 12, []).append(grain.midi_note)
        for wav in wavs:
            pc = PITCH_CLASS_FILES.get(wav.stem)
            if pc is None:
                raise ValueError(f"model {model_dir}: {wav.name} is not a pitch-class file and metadata has no pitched_map")
            if pc not in by_pc:
                raise ValueError(f"model {model_dir}: no grain in metadata.json has pitch class {wav.stem!r}")
            # Review finding #1: the raw median of grains spanning octaves can land on another pitch
            # class (median([36, 48]) = 42 → f#2 for a 'c' file) and even overwrite another key.
            # Snap to THIS file's pitch class: median octave, then pc + 12 * octave.
            octaves = [m // 12 for m in by_pc[pc]]
            midi = int(round(statistics.median(octaves))) * 12 + pc
            note = midi_to_note(midi)
            if note in notes:
                raise ValueError(f"model {model_dir}: pitch-class files {notes[note].name} and {wav.name} both resolve to {note}")
            notes[note] = wav
    return dict(sorted(notes.items(), key=lambda kv: _note_midi(kv[0])))


def _note_midi(note: str) -> int:
    """Inverse of :func:`midi_to_note` (used only for stable ordering)."""
    idx = len(note.rstrip("0123456789-"))
    return NOTE_NAMES.index(note[:idx]) + (int(note[idx:]) + 1) * 12


def resolve_kit(kit_dir: Path) -> dict[str, Path]:
    """Locate the four kit one-shots, failing loudly if any is missing."""
    found = {s: kit_dir / f"{s}.wav" for s in KIT_SOUNDS}
    missing = [f"{s}.wav" for s, p in found.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"kit dir {kit_dir} is missing one-shot(s): {', '.join(missing)}")
    return found


VERIFICATION_FILE = "verification.json"


def sounding_floor(meta: ModelMetadata) -> float | None:
    """The stem's sounding level a sample must reach to be audible: recorded by the trainer, else re-measured from the
    model's source stem (normalised to the trainer's 0.95 peak, so it is on the samples' scale); None when neither exists."""
    if meta.sounding_rms is not None:
        return meta.sounding_rms
    if meta.source_audio and Path(meta.source_audio).is_file():
        import librosa
        y, sr = librosa.load(meta.source_audio, sr=meta.sample_rate or 44100, mono=True)
        y = y / (np.max(np.abs(y)) + 1e-8) * 0.95
        return stem_sounding_rms(y, sr)
    return None


def _take_ok(path: Path, note: str, lo_hi, floor_rms: float | None) -> bool:
    """A further take of a pitch must pass what the main sample passed: audible, and measuring as that note."""
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    midi = _note_midi(note)
    lo = lo_hi[0] or midi_to_hz(midi - VERIFY_OCTAVE_MARGIN_ST)
    hi = lo_hi[1] or midi_to_hz(midi + VERIFY_OCTAVE_MARGIN_ST)
    return not is_silent(y, sr, floor_rms or 0.0) and assess(y, sr, midi, lo, hi).note == midi


def build_instruments(models: list[Path], kit_dir: Path, out_dir: Path, base_url: str,
                      verify: bool = True) -> InstrumentManifest:
    """Copy wavs into ``out_dir`` and write ``out_dir/samples.json``; returns the manifest.

    With ``verify`` (default) every sample is re-measured BEFORE it enters the manifest
    (:func:`pitched_grains.verify_samples`): |error| <= 0.5 st keep, a different uncovered note relabel,
    otherwise (unvoiced / note already covered) drop. ``out_dir/verification.json`` records each decision."""
    base = normalize_base_url(base_url)
    kit = resolve_kit(kit_dir)  # validate everything before writing anything
    plans: dict[str, dict[str, Path]] = {}
    report: dict[str, list[dict]] = {}
    rejected: dict[str, Path] = {}   # parts with no verifiable sample: no instrument, the piece has no such voice
    cover: dict[str, dict] = {}
    takes: dict[str, dict[str, list[Path]]] = {}
    src_names: dict[str, dict[str, str]] = {}
    ranges: dict[str, tuple] = {}
    floors: dict[str, float | None] = {}
    for model_dir in models:
        meta = load_metadata(model_dir)
        name = meta.name or model_dir.name
        if name in plans or name in KIT_SOUNDS:
            raise ValueError(f"duplicate or reserved instrument name {name!r} (model {model_dir})")
        plans[name] = resolve_notes(model_dir, meta)
        # only the melodic instrument's takes are played (the generator writes no .n() for bass: it scored worse)
        takes[name] = {} if name.endswith("_bass") else {note: [model_dir / f for f in files]
                                                         for note, files in meta.variants_map.items()}
        src_names[name] = {note: src.name for note, src in plans[name].items()}
        ranges[name] = meta.pitch_range_hz or (None, None)
        floors[name] = sounding_floor(meta)
        if verify:
            lo_hi = meta.pitch_range_hz or (None, None)
            plans[name], rows = verify_samples(plans[name], fmin=lo_hi[0], fmax=lo_hi[1], floor_rms=sounding_floor(meta))
            report[name] = rows
            if meta.midi_path and Path(meta.midi_path).is_file():
                cover[name] = coverage([n.pitch for n in read_midi_notes(meta.midi_path)],
                                       [_pg_note_midi(n) for n in plans[name]])
            if not plans[name]:
                del plans[name]
                rejected[name] = model_dir
                print(f"build_instruments: model {model_dir}: no sample survived pitch verification - no {name} "
                      f"instrument, the piece has no such voice", file=sys.stderr)
    if rejected and not plans:
        raise ValueError(f"model {', '.join(map(str, rejected.values()))}: no sample survived pitch verification - "
                         "no pitched part to build")

    instruments: dict[str, dict[str, str | list[str]]] = {}
    for name, notes in plans.items():
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        instruments[name] = {}
        for note, src in notes.items():
            rel = f"{name}/{note_filename(note)}"
            shutil.copyfile(src, out_dir / rel)
            instruments[name][note] = rel
            # further takes of the pitch ("note": [main, take 1, ...]; the pattern's .n() picks one, 0 = main).
            # A relabelled main sample has none (its takes were cut under the old label).
            extra = []
            for i, take in enumerate(takes[name].get(note, []) if src.name == src_names[name].get(note) else [], 1):
                if verify and not _take_ok(take, note, ranges[name], floors[name]):
                    continue
                trel = f"{name}/{note_filename(note)[:-4]}_v{i}.wav"
                shutil.copyfile(take, out_dir / trel)
                extra.append(trel)
            if extra:
                instruments[name][note] = [rel, *extra]
    (out_dir / "kit").mkdir(parents=True, exist_ok=True)
    kit_entries: dict[str, list[str]] = {}
    for sound, src in kit.items():
        shutil.copyfile(src, out_dir / "kit" / src.name)
        kit_entries[sound] = [f"kit/{src.name}"]
    vfile = kit_dir / "variants.json"   # several one-shots for a class (drum_oneshots.cut_variants): "bd:N" picks one
    for sound, names in (json.loads(vfile.read_text()) if vfile.is_file() else {}).items():
        for n in names:
            shutil.copyfile(kit_dir / n, out_dir / "kit" / n)
        kit_entries[sound] = [f"kit/{n}" for n in names]

    manifest = InstrumentManifest(base=base, instruments=instruments, kit=kit_entries)
    if verify:
        summary = {n: {a: sum(1 for r in rows if r["action"] == a) for a in ("kept", "relabelled", "dropped")}
                   for n, rows in report.items()}
        (out_dir / VERIFICATION_FILE).write_text(
            json.dumps({"tolerance_st": VERIFY_TOLERANCE_ST, "summary": summary, "coverage": cover,
                        "rejected": sorted(rejected),
                        "samples": report}, indent=2) + "\n",
            encoding="utf-8")
    (out_dir / "samples.json").write_text(json.dumps(manifest.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the hosted note-keyed instrument manifest.")
    ap.add_argument("--models", nargs="+", required=True, type=Path, help="granular model dirs (models/<name>)")
    ap.add_argument("--kit", required=True, type=Path, help="sample pack drums/ dir with bd/sd/hh/oh.wav")
    ap.add_argument("--out", required=True, type=Path, help="output dir (becomes <base-url>)")
    ap.add_argument("--base-url", required=True, help="absolute URL the --out dir is served at")
    ap.add_argument("--no-verify", action="store_true", help="skip the per-sample pitch verification (not advised)")
    args = ap.parse_args(argv)
    try:
        manifest = build_instruments(args.models, args.kit, args.out, args.base_url, verify=not args.no_verify)
    except (FileNotFoundError, ValueError) as exc:
        print(f"build_instruments: {exc}", file=sys.stderr)
        return 1
    summary = {name: sorted(notes) for name, notes in manifest.instruments.items()}
    print(json.dumps({"samples_json": str(args.out / "samples.json"), "base": manifest.base,
                      "instruments": summary, "kit": sorted(manifest.kit)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
