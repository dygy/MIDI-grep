"""Reuse of a finished compare_audio analysis when it is provably the same computation (issue #14).

The calibration loop (``auto-calibrate.sh``, stage 7) scores every candidate render with ``compare_audio.py`` and keeps
the winner's JSON as ``best.cmp.json``. Stage 8 of ``editable-pipeline.sh`` used to analyse that same wav a second time
(a full ~135 s window, plus the chance control). ``compare_audio`` is a pure function of

  * the original's bytes, the rendered wav's bytes, the ``--control`` file's bytes (or no control),
  * the analysis window (``-d``) and the ``--config`` file's bytes (or none),
  * the compare code (``compare_cache.code_version()``: compare_audio.py + compare_cache.py + the numeric libraries).

Every results JSON therefore carries a ``provenance`` block with those identities. ``--reuse-from FILE`` accepts FILE's
analysis only when its provenance equals the one computed from the CURRENT inputs, key for key; a file without
provenance (written by older code), with a failed chance control, or with any differing input is refused and the
analysis is computed as before. The editability stamp is never taken from the reused file: the caller stamps it fresh.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import compare_cache

# The identity of one analysis. ``reused_from`` (below) is bookkeeping and never part of it.
IDENTITY_KEYS = ("code", "original_sha", "rendered_sha", "control_sha", "duration", "config_sha")


def _sha(path: str | None) -> str | None:
    return None if not path else compare_cache.file_digest(path)


def build(original: str, rendered: str, duration: float, control: str | None = None,
          config: str | None = None) -> dict:
    """Provenance of the analysis these inputs would produce. Raises OSError when a named file cannot be read."""
    return {
        "code": compare_cache.code_version(),
        "original_sha": _sha(original),
        "rendered_sha": _sha(rendered),
        "control_sha": _sha(control),
        "duration": float(duration),
        "config_sha": _sha(config),
    }


def mismatch(candidate: dict | None, wanted: dict) -> str | None:
    """None when ``candidate`` (a parsed results JSON) may stand in for the analysis ``wanted`` describes,
    else the reason it may not."""
    if not isinstance(candidate, dict):
        return "no readable results"
    comparison = candidate.get("comparison")
    if not isinstance(comparison, dict):
        return "results hold no comparison (editability-fail payload or failed run)"
    prov = candidate.get("provenance")
    if not isinstance(prov, dict):
        return "results carry no provenance (written by older compare code)"
    for key in IDENTITY_KEYS:
        if key not in prov:
            return f"provenance lacks '{key}'"
        if prov[key] != wanted.get(key):
            return f"{key} differs"
    chance = comparison.get("chance")
    if wanted.get("control_sha") and (not isinstance(chance, dict) or "error" in chance):
        return "the chance control was not scored in those results"
    return None


def load(path: str | Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def try_reuse(path: str | Path, wanted: dict) -> tuple[dict | None, str]:
    """(results, reason). ``results`` is a deep copy of the file's analysis without any editability stamp, or None
    (``reason`` says why the analysis must be computed)."""
    cand = load(path)
    why = mismatch(cand, wanted)
    if why:
        return None, why
    res = copy.deepcopy(cand)
    for key in ("editability", "generation_mode", "editability_violations", "editable_voice_count",
                "texture_voice_count"):
        res.pop(key, None)
    return res, "same inputs, same code"


def stamp(results: dict, wanted: dict, reused_from: str | None = None) -> dict:
    """Write the provenance into ``results`` (in place); ``reused_from`` records that it was not recomputed."""
    prov = {k: wanted[k] for k in IDENTITY_KEYS}
    if reused_from:
        prov["reused_from"] = str(reused_from)
    results["provenance"] = prov
    return results
