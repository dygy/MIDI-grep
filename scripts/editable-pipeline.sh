#!/usr/bin/env bash
# editable-pipeline.sh — one command from a YouTube link to editable Strudel, scored on real playback.
#
# Implements spec 004 technical-considerations §2.1 stages 1-10. Each stage skips when its output
# already exists (use --force to redo). Every number that varies per track (bpm, key, genre, bars,
# generator knobs) is READ from the track's metadata.json / produced by calibrate_dynamic.py via
# scripts/auto-calibrate.sh — this driver sets no per-track constant.
#
# Stages:
#   1 stems+analysis   ./bin/midi-grep extract --url U --render none --iterate 0 --deep-genre=false --codegen none (stage 1b owns the genre; no LLM)
#   2 MIDI per stem    transcribe.py {bass,melodic}.wav -> sample_pack/*.mid (vocals are never transcribed or generated)
#   3 drum onsets      detect_drums_bands.py drums.wav --bpm B -> sample_pack/drums_bands.json
#   3b/3c bass         bass_register.py measure (bass f0); stem_repair.py build (bass filed under drums -> .pipeline/stems view)
#   4 sample pack      build_sample_pack.py
#   5 instruments      midi-grep generative train (bass, lead) + build_instruments.py
#   6 host             upload_r2.py (--r2) | local CORS server on :5555 (--local); default r2, or MIDIGREP_HOSTING=r2|local
#                      (a machine without the Cloudflare token, e.g. the second Mac running autopilot)
#   7 generate+calib.  auto-calibrate.sh (sample-instrument), then auto-calibrate.sh --mode synth
#                      (start = the sample-instrument BEST knobs when present; own env correction)
#   8 score + gate     compare_audio.py -d <whole-bar seconds> --strudel --reuse-from best.cmp.json (stage 7's analysis when the inputs are
#                      byte-identical; the editability verdict is stamped in its JSON) ; eval/gate.py
#   9 promote          pipeline_helpers.py promote -> vNNN/{output.strudel,render.wav,comparison.json,metadata.json}
#  9b eq profile       eq_profile.py <track> <vNNN> -> one `// @eq-profile {json}` line in the promoted output.strudel + vNNN/eq_profile.json
#                      (the owner's Strudel player EQ; failure logged, never fatal)
#  10 report           pipeline_helpers.py report -> vNNN/{report.html,comparison.png,chart_*.png,render_*.wav,
#                      stem_comparison.json,iterations.json,iterations/}; render stems = the renderer with one voice
#                      group sounding (default; --render-stems demucs = Demucs on the render) + Demucs on each
#                      calibration iteration render (~2 min each). A missing/failed report is an ERROR, never a skip.
#  11 visuals          python -m visuals <track> --version vNNN per promoted piece (spec 005) -> vNNN/{visuals.strudel,
#                      visual.jpg,visuals.json,visuals_check/}; after every render, so the Ollama model and the diffusion
#                      model never load beside the renderer (24 GB). output.strudel and the scores stay untouched; a
#                      visuals failure is logged and recorded in the summary ("visuals"), it does not fail the run.
#
# Usage:
#   scripts/editable-pipeline.sh --url <youtube> [--title "<cache folder title>"] [--prefix <slug>]
#       [--genre <g>] [--mode sample-instrument|synth|both] [--iters N] [--synth-iters N] [--optimize N] [--dur <seconds>]
#       [--r2 | --local] [--no-iteration-stems] [--render-stems solo|demucs] [--no-visuals] [--force]
#
#   --url      YouTube link (required unless --title names an already-extracted track dir)
#   --title    locate an already-extracted track dir .cache/stems/<title> (skips stage 1 when complete)
#   --prefix   slug for hosting/model names (default: kebab-case of the track title)
#   --genre    override the genre in metadata.json (the override is logged)
#   --mode     which pieces to build (default both)
#   --iters    cap on sample-instrument calibration iterations (default: calibrate_loop.py MAX_ITERS; the loop
#              stops earlier after PATIENCE steps without a beyond-noise improvement; best iteration is kept)
#   --synth-iters  synth calibration iterations (default = --iters)
#   --optimize N  (off by default) after each mode's calibration loop, N more renders of the knob search
#              (auto-calibrate.sh --optimize, optimize_knobs.py); a calibrated mode without it is calibrated again
#   --dur      render seconds per render (default: the whole bars of the track, bars*240/bpm - never past the
#              song end, so the pattern cannot loop back to bar 0)
#   --r2       host on the project's public R2 bucket (default); --local serves on localhost:5555
#   --no-iteration-stems  stage 10: skip Demucs on each calibration iteration (report keeps the mixes only)
#   --render-stems  stage 10: how vNNN/render_{melodic,drums,bass,vocals} are made. solo (default) = the renderer,
#              one voice group sounding per render (vocals = silence); demucs = Demucs on render.wav (only
#              when working on the separation stage itself)
#   --no-visuals  skip stage 11
#   --force    redo every stage even if its output exists
#   --bpm B    decide the tempo: refine around B, stamp it as bpm_decided and record it in
#              eval/datasets/tempo_decisions.yaml, so every later run of the track keeps it without --bpm (the autopilot
#              uses it for tempo trials on a copy of the track - a trial copy is never recorded)
#
# Requires (checked per stage, not up front): the renderer built (scripts/node/dist; BlackHole + Multi-Output only for
# MIDIGREP_RENDERER=blackhole), wrangler OAuth login for --r2. stdout carries ONLY the final JSON summary;
# progress goes to stderr.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/scripts/python/.venv/bin/python"
SP="$ROOT/scripts/python"
PH=("$PY" "$SP/pipeline_helpers.py")
RENDERER_PY="$SP/renderer.py"   # the one place that reads MIDIGREP_RENDERER (default offline | blackhole); bad value -> exit 2
RENDERER="$("$PY" "$RENDERER_PY" name)" || exit 2
REC="$("$PY" "$RENDERER_PY" script)" || exit 2
BUSY_PATTERN="$("$PY" "$RENDERER_PY" busy-pattern)" || exit 2
GATE="$ROOT/eval/gate.py"
CACHE="$ROOT/.cache/stems"
R2_BUCKET_NAME="4cast"
R2_PUBLIC="https://pub-56831423fee34641805da07cfdaf6812.r2.dev"
R2_ACCOUNT="503e92d7d95838d80c33802d3274f284"
LOCAL_PORT="5555"
COMPARE_SECONDS=""   # derived below from the track: the seconds its generated bars cover (pipeline_helpers.py render-seconds)
if [ "$RENDERER" = offline ]; then
  RENDER_NOTE="render-strudel-offline.js (@strudel/web 1.3.0 OfflineAudioContext, chunked, polyphony 4096)"
else
  RENDER_NOTE="record-strudel-blackhole.js RAW capture + uniform speed correction (ffmpeg wallclock restamp)"
fi

TRIAL_BPM="" URL="" TITLE="" PREFIX="" GENRE_OVERRIDE="" MODE="both" ITERS="" SYNTH_ITERS="" OPTIMIZE="0" DUR="" HOSTING="${MIDIGREP_HOSTING:-r2}" FORCE="" ITER_STEMS_ARG=() RENDER_STEMS_ARG=() VISUALS="1"

usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
log() { echo "[editable-pipeline] $*" >&2; }
die() { echo "[editable-pipeline] ERROR: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do case "$1" in
  --url) URL="${2:?--url needs a value}"; shift 2;;
  --title) TITLE="${2:?--title needs a value}"; shift 2;;
  --prefix) PREFIX="${2:?--prefix needs a value}"; shift 2;;
  --genre) GENRE_OVERRIDE="${2:?--genre needs a value}"; shift 2;;
  --mode) MODE="${2:?--mode needs a value}"; shift 2;;
  --iters) ITERS="${2:?--iters needs a value}"; shift 2;;
  --synth-iters) SYNTH_ITERS="${2:?--synth-iters needs a value}"; shift 2;;
  --optimize) OPTIMIZE="${2:?--optimize needs a number of renders}"; shift 2;;
  --dur) DUR="${2:?--dur needs a value}"; shift 2;;
  --r2) HOSTING="r2"; shift;;
  --local) HOSTING="local"; shift;;
  --no-iteration-stems) ITER_STEMS_ARG=(--no-iteration-stems); shift;;
  --render-stems) RENDER_STEMS_ARG=(--render-stems "${2:?--render-stems needs solo|demucs}"); shift 2;;
  --no-visuals) VISUALS=""; shift;;
  --force) FORCE="1"; shift;;
  --bpm) TRIAL_BPM="${2:?--bpm needs a value}"; shift 2;;
  -h|--help) usage; exit 0;;
  *) echo "unknown arg: $1 (see --help)" >&2; exit 64;;
esac; done

SYNTH_ITERS="${SYNTH_ITERS:-$ITERS}"
case "$MODE" in sample-instrument|synth|both) ;; *) die "--mode must be sample-instrument, synth or both";; esac
case "$HOSTING" in r2|local) ;; *) die "hosting must be r2 or local (MIDIGREP_HOSTING=$HOSTING)";; esac
[ -n "$URL" ] || [ -n "$TITLE" ] || die "need --url (or --title of an already-extracted track)"
[ -x "$PY" ] || die "python venv missing: $PY"

modes() { if [ "$MODE" = both ]; then echo "sample-instrument synth"; else echo "$MODE"; fi; }
# stage_done <file...>: true when every file exists and --force was not given
stage_done() { [ -z "$FORCE" ] || return 1; local f; for f in "$@"; do [ -s "$f" ] || return 1; done; }
jget() { "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));v=d.get(sys.argv[2]);print('' if v is None else v)" "$1" "$2"; }
# built_at <stamp>: the bpm the stage output was built with (recorded in $PW/<stage>.bpm) equals the track's CURRENT bpm.
# A forced re-stamp (stage 1b) can change the bpm; outputs built at another one - or with no record - are rebuilt.
built_at() { [ "$(cat "$1" 2>/dev/null)" = "$BPM" ]; }
# fresh <stamp> <path...>: nothing under the paths is newer than the stamp file (pipeline_helpers.py newer)
fresh() { [ "$("${PH[@]}" newer "$@" 2>/dev/null)" = fresh ]; }
# params_ok <best.params>: in the CURRENT calibration format (6-8 fields). A pre-"no vocals" best.params has 9 (a removed
# CV field) and makes `auto-calibrate.sh --start` exit 64; it is STALE, not migrated: the best.wav/comparison beside it
# came from the old recorder and the old score, so dropping the CV field would only keep a result nobody can trust.
params_ok() { [ "$("${PH[@]}" params-valid "$1" 2>/dev/null)" = ok ]; }
# code_ok <workdir>: the best render there was calibrated by the CURRENT generator/calibrator/metric code (best.code,
# calibration_memory.py code-version). A best from older code is rerun - otherwise a code change never reaches the output.
CODE_VER=""
code_ok() {
  [ -n "$CODE_VER" ] || CODE_VER="$("$PY" "$SP/calibration_memory.py" code-version 2>/dev/null)"
  [ -n "$CODE_VER" ] && [ "$(cat "$1/best.code" 2>/dev/null)" = "$CODE_VER" ]
}
# inputs_key: what a calibration was made FROM - the bpm, the drum hits, the instruments manifest and the stage-3c view.
# A best render made from other inputs (a trial bpm, a new drum detector, a rebuilt pack) is stale even when the code
# is not: before 2026-11-08 stage 7 kept it and the new inputs never reached the piece.
inputs_key() { "${PH[@]}" inputs-key "$BPM" "$PACK/drums_bands.json" "$PACK/instruments/samples.json" "$GEN_STEMS/repair.json" "$BASS_MIDI"; }
inputs_ok() { [ "$(cat "$1/best.inputs" 2>/dev/null)" = "$(inputs_key)" ]; }
stale_reason() {
  if [ -s "$1/best.params" ] && ! params_ok "$1/best.params"; then echo "best.params is in the old (CV) format"
  elif [ -s "$1/best.params" ] && ! code_ok "$1"; then echo "best render is from other code (stamp '$(cat "$1/best.code" 2>/dev/null)', now '$CODE_VER')"
  elif [ -s "$1/best.params" ]; then echo "best render was made from other inputs (bpm / drum hits / instruments / stage-3c view)"; fi
}
# base_ok <samples.json> <expected-base>: the baked _base matches the hosting we are about to use
base_ok() { [ -s "$1" ] && [ "$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('_base',''))" "$1")" = "$2" ]; }

# ---------------------------------------------------------------- locate / stage 1
find_track_dir() {  # prints the cache dir whose metadata.json matches --title or the URL's video id
  "$PY" - "$CACHE" "$TITLE" "$URL" <<'PYF'
import json, sys
from pathlib import Path
cache, title, url = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
if title:
    d = cache / title
    if (d / "metadata.json").is_file():
        print(d)
        sys.exit(0)
    # no dir named after --title: the extractor names the cache after the source's own title (punctuation,
    # accents, truncation), so fall through to the URL's video id
for meta in sorted(cache.glob("*/metadata.json")):
    try:
        vid = json.loads(meta.read_text()).get("video_id") or ""
    except (OSError, ValueError):
        continue
    if vid and vid in url:
        print(meta.parent)
        break
PYF
}

stems_complete() { local d="$1" f; for f in original.wav bass.wav drums.wav melodic.wav vocals.wav metadata.json; do [ -s "$d/$f" ] || return 1; done; }
# The extraction's analysis (bpm) is there: in the track metadata.json (Go writes it since PR #56) or, for a track extracted
# by an older binary, in a vNNN/metadata.json. Without it stage 1b has no tempo to start from (2026-12-29: an extraction
# killed after Demucs left complete stems and no bpm anywhere; stage 1 skipped and the stamp died).
has_analysis() {
  local v
  [ -n "$(jget "$1/metadata.json" bpm 2>/dev/null)" ] && return 0
  for v in "$1"/v[0-9][0-9][0-9]; do [ -n "$(jget "$v/metadata.json" bpm 2>/dev/null)" ] && return 0; done
  return 1
}

# ---------------------------------------------------------------- disk budget (scripts/python/cache_budget.py)
# Prune what is regenerable (iteration renders, superseded pieces, caches) down to MIDIGREP_CACHE_BUDGET_GB, and refuse a
# run when the free disk cannot hold the largest growth a run has shown plus swap headroom (exit 4 = refuse).
cb() { "$PY" "$SP/cache_budget.py" --root "$ROOT" "$@"; }
cb preflight >&2; CB_RC=$?
[ "$CB_RC" -eq 4 ] && die "disk preflight: not enough free disk for a run (see above)"
[ "$CB_RC" -ne 0 ] && log "WARNING: cache_budget.py preflight exited $CB_RC (see above) - continuing"
CACHE_BEFORE="$(cb cache-bytes)" || CACHE_BEFORE=""

TRACK="$(find_track_dir)"
if [ -n "$TRACK" ] && stems_complete "$TRACK" && has_analysis "$TRACK" && [ -z "$FORCE" ]; then
  log "stage 1 skip: stems + metadata exist in $TRACK"
else
  [ -n "$URL" ] || [ -z "$TRACK" ] || URL="$(jget "$TRACK/metadata.json" url 2>/dev/null)"   # the extractor recorded it
  [ -n "$URL" ] || die "stage 1 needs --url (track dir '${TRACK:-$TITLE}' is missing stems)"
  log "stage 1: extract stems + analysis"
  (cd "$ROOT" && ./bin/midi-grep extract --url "$URL" --render none --iterate 0 --deep-genre=false --codegen none) >&2 || die "stage 1 extract failed"
  TRACK="$(find_track_dir)"
  [ -n "$TRACK" ] && stems_complete "$TRACK" || die "stage 1 produced no complete track dir under $CACHE"
fi

META="$TRACK/metadata.json"
# Stage 1b — stamp: the Go cache writes only title/url/video_id here; bpm/key/style live in the
# latest vNNN/metadata.json (spec 004 defect #6). Run the deep genre detector (CLAP, with the
# analysed bpm as prior) and consolidate everything into the track metadata — once.
# Also re-stamp a track whose bpm predates the phase-coherence refinement (no bpm_method).
# And re-stamp when the owner's genre label registry labels the track but the stamp did not come from it (a label added
# after the first run); a calibration made under another genre_ref is then stale (other floors, other neighbours).
KEEP_TEMPO=()
if [ -n "$(jget "$META" bpm)" ] && [ -n "$(jget "$META" bpm_method)" ] && [ -z "$FORCE" ] && [ -z "$GENRE_OVERRIDE" ] \
   && [ "$("${PH[@]}" label-stale "$TRACK" 2>/dev/null)" = stale ]; then
  KEEP_TEMPO=(--keep-tempo); log "stage 1b: the genre stamp is stale (a registry labels the track differently, or it has no metadata verdict yet) - re-stamping the genre"
fi
if [ -z "$(jget "$META" bpm)" ] || [ -z "$(jget "$META" bpm_method)" ] || [ -n "$FORCE" ] || [ ${#KEEP_TEMPO[@]} -gt 0 ]; then
  mkdir -p "$TRACK/.pipeline"
  OLD_REF="$(jget "$META" genre_ref)"; [ -n "$OLD_REF" ] || OLD_REF="$(jget "$META" genre)"   # pre-genre_ref stamp: ref = genre (as below)
  VBPM="$(jget "$META" bpm 2>/dev/null)"   # the extraction's tempo (track metadata, PR #56), else an old binary's vNNN
  [ -n "$VBPM" ] || VBPM="$(for v in "$TRACK"/v[0-9][0-9][0-9]; do jget "$v/metadata.json" bpm 2>/dev/null; done | tail -1)"
  GJ="$TRACK/.pipeline/genre.json"
  if [ ! -s "$GJ" ] || ! grep -q '"audio_embedding"' "$GJ"; then   # a detector JSON without the embedding predates the kNN
    log "stage 1b: deep genre detection (CLAP)"
    "$PY" "$SP/detect_genre_dl.py" "$TRACK/original.wav" ${VBPM:+--bpm "$VBPM"} -o "$GJ" >/dev/null 2>"$TRACK/.pipeline/genre.err" \
      || log "stage 1b: detector failed (see .pipeline/genre.err) — falling back to the heuristic style"
  fi
  # Genre precedence (pipeline_helpers.py stamp): --genre > owner label (eval/datasets/genre_labels.yaml) > kNN of the
  # CLAP embedding against the labelled tracks > CLAP. The kNN needs the labelled tracks' embeddings (cached under
  # .cache/genre-embeddings/): embed the missing ones now - only when the label/override will not decide anyway.
  if [ -z "$GENRE_OVERRIDE" ]; then
    "$PY" "$SP/genre_knn.py" ensure >"$TRACK/.pipeline/genre_knn_ensure.json" 2>>"$TRACK/.pipeline/genre.err" \
      || log "stage 1b: could not embed the labelled tracks for the kNN (see .pipeline/genre.err) - CLAP decides"
  fi
  # Automatic labelling: the genre the track's published metadata (YouTube title/channel/tags/description) names, read
  # by the local LLM (genre_text.py). When it agrees with the audio verdict the stamp writes an automatic label
  # (eval/datasets/genre_labels_auto.yaml); nobody is asked. Unavailable (Ollama / yt-dlp down) = no text evidence.
  TJ=""
  if [ -z "$GENRE_OVERRIDE" ]; then
    TJ="$TRACK/.pipeline/genre_text.json"
    log "stage 1b: genre from the published metadata (genre_text.py)"
    "$PY" "$SP/genre_text.py" "$TRACK" -o "$TJ" >/dev/null 2>>"$TRACK/.pipeline/genre.err" \
      || log "stage 1b: genre_text.py failed (see .pipeline/genre.err) - no metadata evidence this run"
  fi
  "${PH[@]}" stamp "$TRACK" ${GENRE_OVERRIDE:+--genre "$GENRE_OVERRIDE"} ${GJ:+--detector-json "$GJ"} ${TJ:+--text-json "$TJ"} ${KEEP_TEMPO[@]+"${KEEP_TEMPO[@]}"} >&2 \
    || die "stage 1b stamp failed"
  NEW_REF="$(jget "$META" genre_ref)"; [ -n "$NEW_REF" ] || NEW_REF="$(jget "$META" genre)"
  if [ -n "$OLD_REF" ] && [ "$OLD_REF" != "$NEW_REF" ]; then
    log "stage 1b: genre_ref '$OLD_REF' -> '$NEW_REF': calibrations made under the old one are stale"
    for m in $(modes); do rm -f "$TRACK/.pipeline/$m/best.code"; done
  fi
fi
if [ -n "$TRIAL_BPM" ]; then   # a decided tempo (autopilot trial / owner): refined around it, kept by every later stamp
  log "stage 1b: tempo decided at $TRIAL_BPM BPM (--bpm), refining around it (recorded in eval/datasets/tempo_decisions.yaml)"
  "${PH[@]}" set-bpm "$TRACK" "$TRIAL_BPM" >&2 || die "stage 1b: set-bpm $TRIAL_BPM failed"
else
  # A tempo decided on an earlier run (tempo_decisions.yaml) holds on every run without --bpm: the stamp is re-refined
  # around it whenever it says otherwise (the Go cache rewrote metadata.json, a re-extraction stamped its own estimate).
  DEC="$("${PH[@]}" apply-decided-bpm "$TRACK")" || die "stage 1b: apply-decided-bpm failed"
  case "$DEC" in
    *'"status": "applied"'*) log "stage 1b: decided tempo restored from eval/datasets/tempo_decisions.yaml: $DEC";;
    *'"status": "kept"'*) log "stage 1b: decided tempo $(jget "$META" bpm) BPM (eval/datasets/tempo_decisions.yaml)";;
  esac
fi
BPM="$(jget "$META" bpm)"; KEY="$(jget "$META" key)"; GENRE="$(jget "$META" genre)"
DURATION="$(jget "$META" duration)"; TRACK_TITLE="$(jget "$META" title)"
[ -n "$BPM" ] && [ -n "$DURATION" ] || die "metadata.json lacks bpm/duration: $META"
# The scoring REFERENCE is the INSTRUMENTAL (bass+drums+melodic): vocals are never generated, so the singer is not
# part of the target. Plain sample-aligned sum, no normalisation except clipping protection (pipeline_helpers.py).
INSTRUMENTAL="$("${PH[@]}" instrumental "$TRACK")" || die "cannot build instrumental.wav from the bass/drums/melodic stems"
if [ -n "$GENRE_OVERRIDE" ]; then
  log "GENRE OVERRIDE: detector said '${GENRE:-none}', using '$GENRE_OVERRIDE' (--genre)"
  GENRE="$GENRE_OVERRIDE"
fi
[ -n "$GENRE" ] || die "no genre in metadata.json and no --genre given"
# GENRE = best guess (sound palette, generator header, control lookup); GENRE_REF = the genre the REFERENCE tables
# (eval floors, calibration neighbours, recorded floors) are consulted for - the label only when it is trusted
# (override, or a detection that cleared the margin rule), else "unreferenced" (gate: default floor, memory: cold).
GENRE_REF="$(jget "$META" genre_ref)"
log "genre: '$GENRE' (basis $(jget "$META" genre_basis), ref '$GENRE_REF')"
if [ -n "$GENRE_OVERRIDE" ]; then GENRE_REF="$GENRE_OVERRIDE"
elif [ -z "$GENRE_REF" ]; then
  GENRE_REF="$GENRE"
  log "WARNING: legacy genre stamp (no margin verdict) - trusting '$GENRE' as before; re-run with --force to re-detect it"
fi
if [ "$GENRE_REF" = "unreferenced" ]; then
  log "WARNING: GENRE UNCERTAIN - detector best guess '$GENRE' (candidates: $(jget "$META" genre_candidates)) is used for the SOUND PALETTE ONLY."
  log "WARNING: no genre floor is applied (default floor), no calibration neighbours, no floor is recorded, the chance control is a best-guess '$GENRE' track. Pass --genre <g> to decide."
fi
SLUG="${PREFIX:-$("${PH[@]}" slug "${TRACK_TITLE:-$(basename "$TRACK")}")}" || die "cannot derive a slug"
SND="${SLUG//-/_}"      # model / Strudel sound names avoid '-' (mini-notation); hosting prefix keeps kebab
BARS="$("${PH[@]}" num-bars "$DURATION" "$BPM")" || die "cannot derive num-bars"
SONG_SECONDS="$("${PH[@]}" render-seconds "$DURATION" "$BPM")" || die "cannot derive render seconds"
[ -n "$DUR" ] || DUR="$SONG_SECONDS"
COMPARE_SECONDS="$SONG_SECONDS"
log "track='$TRACK' slug=$SLUG bpm=$BPM key='$KEY' genre=$GENRE duration=${DURATION}s bars=$BARS render=${DUR}s compare=${COMPARE_SECONDS}s mode=$MODE host=$HOSTING"

PACK="$TRACK/sample_pack"; PW="$TRACK/.pipeline"; mkdir -p "$PACK" "$PW"
echo "$$" > "$PW/running.pid"; trap 'rm -f "$PW/running.pid"' EXIT   # cache_budget.py never prunes a track a run holds
if [ "$HOSTING" = r2 ]; then HOST_BASE="$R2_PUBLIC/midi-grep"; else HOST_BASE="http://localhost:$LOCAL_PORT"; fi
BASE="$HOST_BASE/$SLUG"; INST_BASE="$BASE/instruments/"

# ---------------------------------------------------------------- stage 2: MIDI per stem
for pair in "bass.wav:bass.mid" "melodic.wav:melodic.mid"; do
  src="${pair%%:*}"; dst="${pair##*:}"
  if stage_done "$PACK/$dst"; then log "stage 2 skip: $dst exists"; continue; fi
  log "stage 2: transcribe $src"
  "$PY" "$SP/transcribe.py" "$TRACK/$src" "$PACK/$dst" >&2 || die "stage 2 transcribe $src failed"
  [ -s "$PACK/$dst" ] || die "stage 2 produced no $dst"
done

# ---------------------------------------------------------------- stage 3: drum onsets
DRUMS_VER="$("$PY" "$SP/detect_drums_bands.py" --version)" || die "detect_drums_bands.py --version failed"
if stage_done "$PACK/drums_bands.json" && [ "$(cat "$PW/drums_bands.bpm" 2>/dev/null)" = "$BPM v$DRUMS_VER" ]; then log "stage 3 skip: drums_bands.json exists (built at bpm $BPM, detector v$DRUMS_VER)"; else
  log "stage 3: drum band onsets (bpm $BPM)"
  rm -f "$PW/drums_bands.bpm"
  "$PY" "$SP/detect_drums_bands.py" "$TRACK/drums.wav" --bpm "$BPM" --out "$PACK/drums_bands.json" >&2 \
    || die "stage 3 detect_drums_bands failed"
  echo "$BPM v$DRUMS_VER" > "$PW/drums_bands.bpm"
fi

# ---------------------------------------------------------------- stage 3b: bass register (f0 of the bass stem)
# bass_register.py measure is a no-op when $PW/bass_f0.json already matches the stem's content hash; the generator
# reads it for the bass window + per-note octave and falls back LOUDLY to the legacy typed window without it.
log "stage 3b: bass f0 / register"
"$PY" "$SP/bass_register.py" measure --stem "$TRACK/bass.wav" --out "$PW/bass_f0.json" >&2 \
  || die "stage 3b bass_register measure failed"

# ---------------------------------------------------------------- stage 3c: bass Demucs filed under drums
# stem_repair.py moves the sustained sub of the drums stem to the bass where the bass stem is silent (no-op when the
# stamp matches) and prints the stems dir the generator and the bass-alone measurement read: its view
# $PW/stems, or the track dir when nothing moved. Stems, MIDI, pack and drum onsets are not touched.
log "stage 3c: bass in the drums stem"
GEN_STEMS="$("$PY" "$SP/stem_repair.py" build --track "$TRACK" --out "$PW/stems" --bpm "$BPM" --bars "$BARS" \
  --bass-f0 "$PW/bass_f0.json")" || die "stage 3c stem_repair failed"
# The bass PART comes from where the bass is: when 3c moved the 808 into the view, the view's bass.wav is transcribed
# (its notes) and is what stage 5 cuts the bass instrument from. Before 2026-11-08 both came from the track's bass.wav:
# BibiBabydoll's bass stem is vocal bleed, so the bass voice played the bleed's notes with grains of the bleed while the
# 808 sat in the view (render bass chroma vs the stem: 0.008).
BASS_DIR="$TRACK"; BASS_MIDI="$PACK/bass.mid"
if [ "$GEN_STEMS" != "$TRACK" ]; then
  BASS_DIR="$GEN_STEMS"; BASS_MIDI="$GEN_STEMS/bass.mid"
  if [ -s "$BASS_MIDI" ] && [ "$BASS_MIDI" -nt "$GEN_STEMS/bass.wav" ]; then log "stage 3c: bass.mid of the view exists"
  else
    log "stage 3c: transcribe the view's bass (the 808 moved there)"
    "$PY" "$SP/transcribe.py" "$GEN_STEMS/bass.wav" "$BASS_MIDI" >&2 || die "stage 3c: transcribe the view's bass failed"
    [ -s "$BASS_MIDI" ] || die "stage 3c produced no $BASS_MIDI"
  fi
fi

# ---------------------------------------------------------------- stage 4: sample pack
# the pack is stamped with the code that cut it (pack.code): a builder change must reach the one-shots
PACK_VER="$("$PY" "$SP/calibration_memory.py" code-version --stage pack 2>/dev/null)"
if stage_done "$PACK/pack.json" "$PACK/samples.json" "$PACK/strudel.json" && base_ok "$PACK/samples.json" "$BASE/" \
   && built_at "$PW/pack.bpm" && [ -n "$PACK_VER" ] && [ "$(cat "$PW/pack.code" 2>/dev/null)" = "$PACK_VER" ]; then
  log "stage 4 skip: sample pack exists for $BASE/ (built at bpm $BPM)"
else
  log "stage 4: build sample pack (bpm $BPM, code ${PACK_VER:-?}, was $(cat "$PW/pack.code" 2>/dev/null || echo none))"
  rm -f "$PW/pack.bpm" "$PW/pack.code"
  key_arg=(); [ -n "$KEY" ] && key_arg=(--key "$KEY")
  "$PY" "$SP/build_sample_pack.py" --stems-dir "$TRACK" --out "$PACK" --bpm "$BPM" ${key_arg[@]+"${key_arg[@]}"} \
    --prefix "$SND" --base-url "$BASE/" >&2 || die "stage 4 build_sample_pack failed"   # SND: sound names never carry '-' 
  echo "$BPM" > "$PW/pack.bpm"
  [ -z "$PACK_VER" ] || echo "$PACK_VER" > "$PW/pack.code"
fi
[ -s "$PACK/drums/bd.wav" ] || die "stage 4 pack has no drums/ one-shots in $PACK/drums"

# ---------------------------------------------------------------- stage 5: instruments
# each model is stamped with the code that cut its grains (.code): a trainer/grain fix must reach the instruments
INST_VER="$("$PY" "$SP/calibration_memory.py" code-version --stage instruments 2>/dev/null)"
INST_MODELS=()   # the instruments this track has: a stem with no transcribed notes has no part to play
for pair in "bass:bass.wav" "lead:melodic.wav"; do
  role="${pair%%:*}"; src="${pair##*:}"; mdir="$ROOT/models/${SND}_$role"
  if [ "$role" = bass ]; then sdir="$BASS_DIR"; midi="$BASS_MIDI"; else sdir="$TRACK"; midi="$PACK/${src%.wav}.mid"; fi
  # what the grains are cut from: retrain when it changes (the view appears / the 808 moves / the transcription changes)
  srckey="$("${PH[@]}" inputs-key "-" "$sdir/$src" "$midi")"
  # A stem Basic Pitch found no notes in has no such part (Tatuagem No Pescoco 2026-11-07: the bass stem is Demucs
  # bleed at -63 dB, the low end is a tuned 808 KICK in the drums stem). The generator then writes no voice for it;
  # there is nothing to cut grains from. An unreadable MIDI prints nothing and is trained as before (and fails there).
  if [ "$("${PH[@]}" midi-notes "$midi" 2>/dev/null)" = 0 ]; then
    log "stage 5: no $role part ($(basename "$midi") has no notes) - no ${SND}_$role instrument, the piece has no $role voice"
    continue
  fi
  INST_MODELS+=("$mdir")
  # a model trained before note-aligned grains (no grain_mode) or by other grain code is retrained
  if stage_done "$mdir/metadata.json" && [ "$(jget "$mdir/metadata.json" grain_mode)" = notes ] \
     && [ -n "$INST_VER" ] && [ "$(cat "$mdir/.code" 2>/dev/null)" = "$INST_VER" ] \
     && [ "$(cat "$mdir/.source" 2>/dev/null)" = "$srckey" ]; then
    log "stage 5 skip: models/${SND}_$role trained"; continue; fi
  log "stage 5: train granular ${SND}_$role from $sdir/$src (note-aligned, $midi)"   # one grain per transcribed note
  (cd "$ROOT" && ./bin/midi-grep generative train "$sdir/$src" --name "${SND}_$role" --mode granular \
      --midi "$midi" --output "$ROOT/models") >&2 \
    || die "stage 5 train ${SND}_$role failed"
  [ -z "$INST_VER" ] || echo "$INST_VER" > "$mdir/.code"
  echo "$srckey" > "$mdir/.source"
done
# the manifest is rebuilt when its inputs (the drum kit from stage 4, the models trained above) are newer than it
if stage_done "$PACK/instruments/samples.json" "$PACK/instruments/verification.json" && base_ok "$PACK/instruments/samples.json" "$INST_BASE" \
   && fresh "$PACK/instruments/samples.json" "$PACK/drums" ${INST_MODELS[@]+"${INST_MODELS[@]}"}; then
  log "stage 5 skip: instruments/samples.json exists for $INST_BASE"
else
  log "stage 5: assemble instruments manifest"
  [ ${#INST_MODELS[@]} -gt 0 ] || die "stage 5: neither the bass nor the melodic stem has transcribed notes - no pitched part to build"
  "$PY" "$SP/build_instruments.py" --models ${INST_MODELS[@]+"${INST_MODELS[@]}"} \
    --kit "$PACK/drums" --out "$PACK/instruments" --base-url "$INST_BASE" >&2 \
    || die "stage 5 build_instruments failed"
fi

# ---------------------------------------------------------------- stage 6: host
SRV_PID=""
cleanup() { [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null; [ -n "${SERVE_ROOT:-}" ] && rm -rf "$SERVE_ROOT"; rm -f "$PW/running.pid"; }
trap cleanup EXIT
if [ "$HOSTING" = r2 ]; then
  # upload_r2.py is incremental: it hashes only what Strudel fetches (the manifests + the files they reference; analysis
  # files such as drums_bands.json are never served) and uploads only files whose hash differs from .uploaded.json.
  # No .uploaded.json (e.g. a legacy .uploaded base string), another base, or --force -> one full upload.
  R2_ARGS=(--pack-dir "$PACK" --prefix "midi-grep/$SLUG" --bucket "$R2_BUCKET_NAME" --public-base "$R2_PUBLIC" --backend wrangler)
  [ -n "$FORCE" ] && R2_ARGS+=(--full)
  if [ -z "$FORCE" ] && "$PY" "$SP/upload_r2.py" ${R2_ARGS[@]+"${R2_ARGS[@]}"} --check >/dev/null 2>&1 \
     && curl -fsI -o /dev/null "$INST_BASE""samples.json"; then
    log "stage 6 skip: served files unchanged since the last upload to $BASE"
  else
    log "stage 6: upload changed pack files to R2 ($R2_BUCKET_NAME/midi-grep/$SLUG)"
    CLOUDFLARE_ACCOUNT_ID="$R2_ACCOUNT" "$PY" "$SP/upload_r2.py" ${R2_ARGS[@]+"${R2_ARGS[@]}"} >&2 || die "stage 6 upload_r2 failed"
    curl -fsI -o /dev/null "$INST_BASE""samples.json" || die "stage 6: $INST_BASE""samples.json not publicly reachable after upload"
    echo "$BASE" > "$PACK/.uploaded"
  fi
else
  if curl -fsI -o /dev/null "$INST_BASE""samples.json"; then log "stage 6 skip: local server already serving $BASE"; else
    SERVE_ROOT="$(mktemp -d)"; ln -sfn "$PACK" "$SERVE_ROOT/$SLUG"
    cat > "$SERVE_ROOT/_serve.py" <<'PYSRV'
import http.server, socketserver, sys, os
os.chdir(sys.argv[2])
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*'); super().end_headers()
    def log_message(self, *a): pass
class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True; allow_reuse_address = True
S(("", int(sys.argv[1])), H).serve_forever()
PYSRV
    "$PY" "$SERVE_ROOT/_serve.py" "$LOCAL_PORT" "$SERVE_ROOT" >"$SERVE_ROOT/_serve.log" 2>&1 &
    SRV_PID=$!
    for _ in $(seq 1 20); do curl -fsI -o /dev/null "$INST_BASE""samples.json" && break; sleep 0.5; done
    curl -fsI -o /dev/null "$INST_BASE""samples.json" || die "stage 6: local server not reachable at $BASE"
    log "stage 6: serving $PACK at $BASE (stopped when this script exits)"
  fi
fi

# ---------------------------------------------------------------- render preflight helpers
probe_blackhole() {  # 3 s capture, 20 s hard watchdog (no pkill -9), abort with a clear message
  local out="$PW/probe.wav"; rm -f "$out"
  ffmpeg -nostdin -loglevel error -f avfoundation -i ":BlackHole 2ch" -t 3 -y "$out" >/dev/null 2>&1 &
  local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 20 ]; do sleep 1; waited=$((waited + 1)); done
  if kill -0 "$pid" 2>/dev/null; then kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    die "BlackHole capture probe hung for 20 s (wedged avfoundation/BlackHole). Re-select the Multi-Output device or restart coreaudiod, then re-run."; fi
  wait "$pid" 2>/dev/null
  [ -s "$out" ] || die "BlackHole capture probe produced no audio file. Is 'BlackHole 2ch' installed and a Multi-Output Device selected as system output?"
  log "BlackHole probe OK ($(wc -c < "$out" | tr -d ' ') bytes)"
}
guard_no_recorder() {
  local p; p="$(pgrep -f "$BUSY_PATTERN" || true)"
  [ -z "$p" ] || die "another record-strudel-blackhole process is running (pid $p); one render at a time"
}
preflight_render() {
  [ -f "$REC" ] || die "node renderer not built: (cd scripts/node && npm run build)"
  "$PY" "$RENDERER_PY" browser >/dev/null || die "renderer browser missing (see above)"
  [ "$RENDERER" = blackhole ] || return 0   # offline: no device to guard or probe
  guard_no_recorder; probe_blackhole
}

# ---------------------------------------------------------------- stage 7: generate + calibrate
# optimized <workdir>: --optimize N asks for nothing, or the BEST there already had a search of at least N renders
optimized() { [ "$OPTIMIZE" = 0 ] || [ "$(cat "$1/best.optimized" 2>/dev/null || echo 0)" -ge "$OPTIMIZE" ]; }

run_sample_instrument() {
  local W="$PW/sample-instrument"; mkdir -p "$W"
  if stage_done "$W/best.strudel" "$W/best.wav" "$W/best.cmp.json" "$W/best.params" && params_ok "$W/best.params" && code_ok "$W" && inputs_ok "$W" && optimized "$W"; then
    log "stage 7 skip (sample-instrument): best render exists in $W"; return 0; fi
  local why; why="$(stale_reason "$W")"; [ -z "$why" ] || log "stage 7 (sample-instrument): $why - stale, rerunning"
  rm -f "$W/result.json"   # a rerun invalidates what stages 8-9 derived from the old best render
  preflight_render
  log "stage 7: auto-calibrate sample-instrument (iters cap=${ITERS:-default})"
  key_arg=(); [ -n "$KEY" ] && key_arg=(--key "$KEY")
  "$ROOT/scripts/auto-calibrate.sh" --stems "$TRACK" --gen-stems "$GEN_STEMS" --base "$BASE" --inst "$INST_BASE""samples.json" \
    --bpm "$BPM" ${key_arg[@]+"${key_arg[@]}"} --genre "$GENRE" --genre-ref "$GENRE_REF" --bars "$BARS" ${ITERS:+--iters "$ITERS"} --dur "$DUR" \
    --bass-sound "${SND}_bass" --lead-sound "${SND}_lead" --optimize "$OPTIMIZE" \
    --mode sample-instrument --workdir "$W" 2>&1 | tee "$W/calibrate.log" >&2
  local cal_rc="${PIPESTATUS[0]}"
  [ "$cal_rc" -eq 0 ] || die "sample-instrument auto-calibrate exited $cal_rc (see $W/calibrate.log)"
  local best; best="$(grep '^BEST:' "$W/calibrate.log" | tail -1)"
  [ -n "$best" ] && [ -s "$W/best.wav" ] || die "auto-calibrate produced no BEST render (see $W/calibrate.log)"
  inputs_key > "$W/best.inputs"
  # "BEST: calN overall=X  params: BM SG CL LLPF HG MG BL LH SU stem|off" (BL = bass-lpf, LH = lead high-pass Hz; 0 = generator default;
  # SU = sub octave up; the last token = the calibrator-chosen --bass-shape, carried into the stage-9 generator note below)
  echo "${best##*params: }" > "$W/best.params"
  echo "$OPTIMIZE" > "$W/best.optimized"
  code_ok "$W" || echo "$CODE_VER" > "$W/best.code"
  sleep 3
}

run_synth() {
  local W="$PW/synth"; mkdir -p "$W"
  if stage_done "$W/best.strudel" "$W/best.wav" "$W/best.cmp.json" "$W/best.params" && params_ok "$W/best.params" && code_ok "$W" && inputs_ok "$W" && optimized "$W"; then
    log "stage 7 skip (synth): best render exists in $W"; return 0; fi
  local why; why="$(stale_reason "$W")"; [ -z "$why" ] || log "stage 7 (synth): $why - stale, rerunning"
  rm -f "$W/result.json"
  preflight_render
  # Start from the sample-instrument BEST knobs when present (6, 7 or 8 fields, passed to --start UNSPLIT);
  # otherwise the calibrator's cold-start defaults. The synth pass then runs its own calibration loop
  # (knobs + per-bar env correction measured on SYNTH renders), writing $W/best.env.json for stage 9.
  local start_arg=() knobs=""
  # Only a sample-instrument best made from the CURRENT inputs (bpm included): one calibrated at another tempo is a
  # different grid and seeded the synth search with knobs that fit nothing here.
  if [ -s "$PW/sample-instrument/best.params" ] && params_ok "$PW/sample-instrument/best.params" && inputs_ok "$PW/sample-instrument"; then
    # Seed the magnitudes (fields 1-8) but NOT the sub-sine octave (9th): whether the sine layer sounds better an
    # octave up depends on the main layer (a recorded sample vs a sawtooth) - Regime CLT synth seeded with the sample's
    # su=1 scored 0.682 and FAILED the gate, while its own octave trial from su=0 reached 0.763. Synth re-trials it.
    knobs="$(cut -d' ' -f1-8 "$PW/sample-instrument/best.params")"
    start_arg=(--seed "$knobs")   # a FALLBACK: ClickHouse (this track's synth best, else the nearest track's) wins when it has one
    log "stage 7: synth calibration seed (used only when ClickHouse has no synth history for it): sample-instrument knobs $knobs"
  else
    log "stage 7: no current sample-instrument calibration (none, or made from other inputs / another bpm); synth calibration starts from memory or cold-start defaults"
  fi
  local key_arg=(); [ -n "$KEY" ] && key_arg=(--key "$KEY")
  log "stage 7: auto-calibrate synth (iters cap=${SYNTH_ITERS:-default})"
  "$ROOT/scripts/auto-calibrate.sh" --stems "$TRACK" --gen-stems "$GEN_STEMS" --base "$BASE" \
    --bpm "$BPM" ${key_arg[@]+"${key_arg[@]}"} --genre "$GENRE" --genre-ref "$GENRE_REF" --bars "$BARS" ${SYNTH_ITERS:+--iters "$SYNTH_ITERS"} --dur "$DUR" \
    --optimize "$OPTIMIZE" --mode synth --workdir "$W" ${start_arg[@]+"${start_arg[@]}"} 2>&1 | tee "$W/calibrate.log" >&2
  local cal_rc="${PIPESTATUS[0]}"
  [ "$cal_rc" -eq 0 ] || die "synth auto-calibrate exited $cal_rc (see $W/calibrate.log)"
  local best; best="$(grep '^BEST:' "$W/calibrate.log" | tail -1)"
  [ -n "$best" ] && [ -s "$W/best.wav" ] || die "synth auto-calibrate produced no BEST render (see $W/calibrate.log)"
  inputs_key > "$W/best.inputs"
  # "BEST: calN overall=X  params: BM SG CL LLPF HG MG BL LH SU stem|off" (the chosen bass shape is the last token)
  echo "${best##*params: }" > "$W/best.params"
  echo "$OPTIMIZE" > "$W/best.optimized"
  code_ok "$W" || echo "$CODE_VER" > "$W/best.code"
  sleep 3
}

# ---------------------------------------------------------------- stage 10: report
# report_stage <mode> <vNNN dir>: charts + render stems + per-stem comparison + iteration history +
# report.html (idempotent per artifact). The mode's calibration workdir supplies the iteration history.
report_stage() {
  local mode="$1" vdir="$2" W="$PW/$1" gate_arg=()
  [ -z "$vdir" ] || vdir="$TRACK/$(basename "$vdir")"   # result.json may hold another checkout's absolute path
  [ -n "$vdir" ] && [ -d "$vdir" ] || die "stage 10 ($mode): promoted version dir missing: '$vdir'"
  [ -s "$W/gate.txt" ] && gate_arg=(--gate-verdict "$(jget "$W/result.json" gate_verdict)" \
    --gate-message "$(tr '\n' ' ' < "$W/gate.txt")")
  # stage 9b: the listening EQ profile (one `// @eq-profile` line in the PROMOTED output.strudel + eq_profile.json) before the
  # report and visuals read the piece. Never touches $W/best.strudel / best.code; a failure is logged, never fatal.
  "$PY" "$SP/eq_profile.py" "$TRACK" "$(basename "$vdir")" >/dev/null 2>"$W/eq_profile.log" \
    && log "stage 9b: eq profile $mode -> $(basename "$vdir")/eq_profile.json" \
    || log "stage 9b: WARNING - eq profile failed for $mode (see $W/eq_profile.log)"
  log "stage 10: report $mode -> $vdir"
  "${PH[@]}" report --track-dir "$TRACK" --version "$(basename "$vdir")" --seconds "$COMPARE_SECONDS" \
    --calib-workdir "$W" --stems-view "$GEN_STEMS" ${ITER_STEMS_ARG[@]+"${ITER_STEMS_ARG[@]}"} ${RENDER_STEMS_ARG[@]+"${RENDER_STEMS_ARG[@]}"} ${FORCE:+--force} ${gate_arg[@]+"${gate_arg[@]}"} >&2 \
    || die "stage 10 report failed for $mode ($vdir)"
  [ -s "$vdir/report.html" ] || die "stage 10 produced no $vdir/report.html"
}

# ---------------------------------------------------------------- stages 8-9: score, gate, promote
score_and_promote() {
  local mode="$1"; local W="$PW/$mode"; local STR="$W/best.strudel" WAV="$W/best.wav" CJ="$W/comparison.json"
  if stage_done "$W/result.json"; then
    log "stage 8-9 skip ($mode): result.json exists"
    report_stage "$mode" "$(jget "$W/result.json" version_dir)"   # a run promoted before stage 10 existed (or whose report failed) still gets one
    return 0
  fi
  log "stage 8: score $mode (compare_audio -d $COMPARE_SECONDS --strudel)"
  # Chance control: a DIFFERENT same-genre reference track scored against this INSTRUMENTAL reference by the same function.
  local control control_arg=() control_rc=0
  control="$("${PH[@]}" control --genre "$GENRE" --exclude-key "$(basename "$TRACK")")" || control_rc=$?
  case "$control_rc" in
    0) control_arg=(--control "$control"); log "stage 8: chance control = $control";;
    3) log "stage 8: no control track (no other $GENRE reference track in the cache)";;
    *) die "stage 8: control lookup FAILED (rc=$control_rc) - fix eval/datasets/reference_tracks.yaml; not scoring without the chance check";;
  esac
  # Stage 7 already analysed this very wav (best.cmp.json: same instrumental, same -d window, same control). compare_audio
  # reuses that analysis only when its provenance (file bytes, window, control, compare code version) equals this call's,
  # else it analyses as before. The editability verdict is stamped by this same call - no second editability_check run.
  local cmp_rc=0 reuse_arg=()
  [ -s "$W/best.cmp.json" ] && reuse_arg=(--reuse-from "$W/best.cmp.json")
  "$PY" "$SP/compare_audio.py" "$INSTRUMENTAL" "$WAV" -d "$COMPARE_SECONDS" -j --perceptual --strudel "$STR" -o "$CJ" \
    ${reuse_arg[@]+"${reuse_arg[@]}"} ${control_arg[@]+"${control_arg[@]}"} \
    >"$W/compare.stdout" 2>"$W/compare.stderr" || cmp_rc=$?
  [ -s "$CJ" ] || die "stage 8 compare_audio wrote no comparison.json for $mode (rc=$cmp_rc, see $W/compare.stderr)"
  grep -h '^compare: ' "$W/compare.stderr" | sed 's/^/stage 8: /' >&2 || true
  # editability = the verdict compare_audio stamped into the JSON (same detector; a replay writes {"editability":"fail",
  # "comparison":null} and exits 3, is never scored). edit_rc keeps editability_check.py's 0 pass / 1 fail.
  local edit_rc=0 gate_rc=0
  [ "$(jget "$CJ" editability)" = pass ] || edit_rc=1
  # Spec 004 §2.3 (amended 2026-10-29): a genre with no measured floor AND >= 2 owner-labelled tracks gets one from THIS run (measured − margin),
  # never typed by hand; brazilian_funk already has floors, so this is a no-op for it.
  local vdir_planned; vdir_planned="$("${PH[@]}" next-version "$TRACK")"   # the dir stage 9 will promote into
  "${PH[@]}" record-floor --thresholds "$ROOT/eval/thresholds.yaml" --mode "$mode" --genre "$GENRE_REF" \
    --comparison "$CJ" --run "$(basename "$TRACK")/$(basename "$vdir_planned")" >&2 || log "stage 8: record-floor skipped/failed (see above)"
  "$PY" "$GATE" "$CJ" --genre "$GENRE_REF" --mode "$mode" >"$W/gate.txt" 2>&1 || gate_rc=$?
  log "stage 8: $mode editability_rc=$edit_rc gate_rc=$gate_rc :: $(tr '\n' ' ' < "$W/gate.txt")"

  log "stage 9: promote $mode"
  local vdir env_arg=()
  [ -s "$W/best.env.json" ] && env_arg=(--env-correction "$W/best.env.json")
  vdir="$("${PH[@]}" promote --track-dir "$TRACK" --mode "$mode" --strudel "$STR" --wav "$WAV" --comparison "$CJ" \
    --generator "generate_dynamic_strudel.py --mode $mode (knobs from calibrate_dynamic.py: $(cat "$W/best.params"); final --master-gain $([ -s "$W/best.master" ] && cat "$W/best.master" || echo "= the 6th knob"); genre $GENRE; bars $BARS)" \
    --render "$RENDER_NOTE; -d $DUR; pack served from $BASE/" \
    --compare "compare_audio.py -d $COMPARE_SECONDS --strudel vs instrumental.wav (detector-stamped)" ${env_arg[@]+"${env_arg[@]}"})" \
    || die "stage 9 promote failed for $mode"
  # calibration memory: the promoted version (knobs + scores + env) becomes a recorded row; a failure here never stops the run
  "$PY" "$SP/calibration_memory.py" record-promoted --track-dir "$TRACK" --version "$(basename "$vdir")" 2>&1 | grep -v '^  \[ClickHouse\]' >&2 \
    || log "stage 9: WARNING - could not record $(basename "$vdir") in ClickHouse"
  "$PY" - "$W/result.json" "$mode" "$vdir" "$STR" "$WAV" "$CJ" "$edit_rc" "$gate_rc" "$W/gate.txt" <<'PYR'
import json, sys
out, mode, vdir, strudel, wav, cj, edit_rc, gate_rc, gate_txt = sys.argv[1:10]
meta = json.load(open(f"{vdir}/metadata.json"))
json.dump({
    "mode": mode, "version_dir": vdir, "strudel": f"{vdir}/output.strudel", "render": f"{vdir}/render.wav",
    "comparison": f"{vdir}/comparison.json", "editability": meta["editability"],
    "editability_rc": int(edit_rc), "gate_rc": int(gate_rc), "gate_verdict": "PASS" if int(gate_rc) == 0 else "FAIL",
    "gate_message": open(gate_txt).read().strip(),
    "report": f"{vdir}/report.html",
    "similarity_overall": meta["similarity_overall"], "similarity_section_aware": meta["similarity_section_aware"],
    "frequency_balance": meta["frequency_balance"], "tempo_similarity": meta["tempo_similarity"],
}, open(out, "w"), indent=2)
PYR
  report_stage "$mode" "$vdir"
}

for m in $(modes); do
  if [ -n "$FORCE" ]; then rm -f "$PW/$m/result.json" "$PW/$m/best.params"; fi
  case "$m" in sample-instrument) run_sample_instrument;; synth) run_synth;; esac
  score_and_promote "$m"
done

# ---------------------------------------------------------------- stage 11: visuals
# visuals_stage <mode>: the Hydra visuals for the mode's promoted piece. Writes $PW/<mode>/visuals.status (the summary
# reads it): "ok", "skipped (--no-visuals)" or "FAILED rc=N (see visuals.log)".
visuals_stage() {
  local mode="$1" W="$PW/$1" vdir rc=0
  vdir="$TRACK/$(basename "$(jget "$W/result.json" version_dir)")"
  if [ -z "$VISUALS" ]; then echo "skipped (--no-visuals)" > "$W/visuals.status"; return 0; fi
  if stage_done "$vdir/visuals.strudel" "$vdir/visuals.json"; then
    log "stage 11 skip ($mode): $(basename "$vdir")/visuals.strudel exists"; echo ok > "$W/visuals.status"; return 0
  fi
  log "stage 11: visuals $mode -> $vdir (log $W/visuals.log)"
  (cd "$SP" && "$PY" -m visuals "$TRACK" --version "$(basename "$vdir")") >"$W/visuals.log" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$vdir/visuals.strudel" ]; then
    echo ok > "$W/visuals.status"
    log "stage 11: $mode $(grep -E '^\[visuals\] (chain|check):' "$W/visuals.log" | tr '\n' ' ')"
  else
    echo "FAILED rc=$rc (see $W/visuals.log)" > "$W/visuals.status"
    log "stage 11: WARNING - visuals FAILED for $mode (rc=$rc): $(tail -3 "$W/visuals.log" | tr '\n' ' ')"
  fi
}
for m in $(modes); do visuals_stage "$m"; done

# ---------------------------------------------------------------- stage 12: self-diagnosis
# scripts/python/diagnose.py: every score component of the mix and of each stem against the reference tracks' range, the
# tempo stamp against the measured tempi, the worst sections. No audio is loaded. The flags ride in the summary (a run is
# never reported by its overall score alone); a diagnosis failure is logged, it does not fail the run.
for m in $(modes); do
  vdir="$TRACK/$(basename "$(jget "$PW/$m/result.json" version_dir)")"
  if "$PY" "$SP/diagnose.py" run "$vdir" --track "$TRACK" >"$PW/$m/diagnosis.txt" 2>"$PW/$m/diagnosis.err"; then
    sed 's/^/[editable-pipeline] stage 12: /' "$PW/$m/diagnosis.txt" >&2
  else
    log "stage 12: WARNING - diagnosis FAILED for $m: $(tail -3 "$PW/$m/diagnosis.err" | tr '\n' ' ')"
  fi
done

# ---------------------------------------------------------------- stage 13: disk budget
# Record how much this run grew the cache (the next preflight's need), release the track, prune to the budget.
if [ -n "$CACHE_BEFORE" ] && CACHE_PEAK="$(cb cache-bytes)"; then cb record-growth "$CACHE_BEFORE" "$CACHE_PEAK"; fi
rm -f "$PW/running.pid"
cb prune >&2 || log "stage 13: WARNING - the cache is over budget after pruning everything regenerable (see above)"

# ---------------------------------------------------------------- final JSON summary (stdout)
RESULTS=(); for m in $(modes); do RESULTS+=("$PW/$m/result.json"); done
"$PY" - "$TRACK" "$SLUG" "$BPM" "$KEY" "$GENRE" "$BARS" "$BASE" "$HOSTING" ${RESULTS[@]+"${RESULTS[@]}"} <<'PYS'
import json, os, sys
track, slug, bpm, key, genre, bars, base, hosting, *results = sys.argv[1:]
runs = [json.load(open(p)) for p in results]
for p, r in zip(results, runs):  # stage 11: visuals.status beside result.json; the version dir's visuals.json if made
    st = os.path.join(os.path.dirname(p), "visuals.status")
    vj = os.path.join(track, os.path.basename(r["version_dir"]), "visuals.json")
    r["visuals"] = open(st).read().strip() if os.path.exists(st) else "not run"
    if os.path.exists(vj):
        v = json.load(open(vj))
        r["visuals_chain"] = v.get("chain_source")
        r["visuals_check"] = (v.get("check") or {}).get("verdict")
    dj = os.path.join(track, os.path.basename(r["version_dir"]), "diagnosis.json")   # stage 12
    if os.path.exists(dj):
        d = json.load(open(dj))
        r["diagnosis"] = {"red_count": d["red_count"], "flags": d["flags"], "worst_sections": d["worst_sections"],
                          "tempo": d["tempo"]}
    else:
        r["diagnosis"] = {"red_count": None, "flags": ["diagnosis did not run (see .pipeline/<mode>/diagnosis.err)"]}
print(json.dumps({
    "track_dir": track, "slug": slug, "bpm": float(bpm), "key": key, "genre": genre, "num_bars": int(bars),
    "hosting": hosting, "samples_base": base, "runs": runs,
    "all_gates_passed": all(r["gate_verdict"] == "PASS" for r in runs),
    "all_editable": all(r["editability"] == "pass" for r in runs),
    "red_flags": sum((r["diagnosis"].get("red_count") or 0) for r in runs),
}, indent=2))
PYS
