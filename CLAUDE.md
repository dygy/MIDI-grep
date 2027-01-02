# CLAUDE.md - Project Context for Claude Code

This file provides context for Claude Code when working on this project.

## AWOS baseline

This repo runs the AWOS spec-driven workflow at **npm `@provectusinc/awos@1.5.0`** (migration
version 3, upgraded 2026-10-09). Update with `npx @provectusinc/awos@latest --overwrite` from the
repo root — the wrappers in `.claude/commands/awos/` are stock indirection, not customizations, so
overwriting is correct; never hand-edit `.awos/`. Layout:

- `.awos/` — framework internals (commands, templates, scripts). Overwritten on update.
- `.claude/commands/awos/` — `/awos:product|architecture|hire|spec|tech|tasks|implement|verify`
  wrappers. `/awos:roadmap` is retired upstream; `context/product/roadmap.md` is ours to keep by hand.
- `.claude/commands/{implement-feature,fix-bug,session-init}.md` — the project's delivery flow,
  generated from the (now upstream-removed) `/awos:flow` templates. Decisions live in
  `context/product/delivery-flow.md`; edit these files directly to change the flow.
- `.claude/agents/` — hired specialist roster (`context/product/hired-agents.md` is the coverage
  record); `.claude/skills/` — project skills they bind to.
- `.claude/hooks/` + `.claude/settings.json` — `branch-current.sh` (blocking: no PR/branch from a
  stale base), `docs-freshness.sh` (advisory), SessionStart pointer to `/session-init`.
- `.mcp.json` — `loop` (render/compare/eval gate), `playwright`, `awos-recruitment`.
- **Strudel MCP (2026-11-13, owner's own, `strudel-client` spec 018)** — use it, don't guess Strudel names:
  - `strudel-local` (stdio, local-scope `claude mcp add`, NOT in `.mcp.json`: it points at
    `~/WebstormProjects/strudel-client/packages/mcp-local/dist/cli.mjs`; `strudel_mcp_js` is not on npm yet).
    `check_code` of ANY size (parse only; a 62 KB `output.strudel` in ~50 ms) and `summarize_pattern` / `run_pattern`
    (QuickJS sandbox, core/mini/tonal only, `samples()` skipped; sounds, events per cycle, note range in ~2.5 s, no audio).
    Run both on a generated piece before spending a render on it.
    `upload_track` (2026-11-14, strudel-client PR #7) saves a `.strudel` file from disk to the owner's online library
    (create, or `trackId` = update after reading its version) - a piece never goes through the conversation. One-time
    sign-in `node ~/WebstormProjects/strudel-client/packages/mcp-local/dist/cli.mjs login` (tokens in
    `~/.config/strudel-mcp/auth.json`, refreshed by themselves). Deliver batches with it, one subfolder of `midi-grep` per
    batch (e.g. `midi-grep/synth-2026-11-14`); the owner's own subfolders (v1, v2, v3-hydra) are not touched.
  - claude.ai connector `strudel` (`strudel.dygy.app/mcp`, the owner's Strudel library): `lookup_function` /
    `search_functions` / `list_sounds` for names; `check_code` capped at 512 bytes; `create_folder` / `create_track` /
    `update_track` (read first, `expectedVersion`) for small edits - after a batch the best piece per track and mode
    goes to the library folder `midi-grep` (via strudel-local `upload_track`, above). `play`/`update_code` sound on the owner's speakers - only when
    asked. Never delete there without asking. Neither server is reachable from the Python pipeline - session-side only.
- `context/product/` — product-definition, values, architecture, delivery-flow, hired-agents;
  `context/spec/NNN-<slug>/` — functional-spec, technical-considerations, tasks (+ flow-log).

Reference install at the same level: the Citation orchestrator repo
(`~/PycharmProjects/proj-citation-audit-context`).

## Working Agreement (governance)

These rules govern *how* to work, independent of the audio domain.

### Improvement Loop (owner preference, 2026-10-19)
Sound-quality work runs as a continuous self-testing loop on ONE `improve/<theme>` branch — measure → fix +
regression test → static gate → render + score both reference tracks vs the previous best → commit if it improved,
revert if not → next gap. No PR / `/code-review` / keep-drop question per change; one PR per batch.
Details: `context/product/delivery-flow.md` §11.

### Merge PRs yourself (owner rule, 2026-11-13)
Every PR is merged by the session that opened it as soon as the static gate (Go / pytest / Node) is green and the
review findings are fixed - no "merge now / leave open" question, no waiting for the owner ("у нас тут не ентерпрайз").
Default `gh pr merge <n> --squash --delete-branch`; a stacked chain is merged bottom-up with `--merge` so the later
branches stay ancestors. Then update `context/product/roadmap.md` Shipped. Still asked: product decisions and
irreversible actions outside the repo (deleting data, publishing, external services).

### Clarifying Questions Budget
Ask at most ONE round of clarifying questions before taking action. If the request is ambiguous, pick the most likely interpretation, state your assumption, and proceed. Do not use `AskUserQuestion` for routine git operations, stash decisions, or small implementation choices.

### Handling Local Changes
When git operations are blocked by local changes, do NOT prompt for each option. Default: stash with a descriptive name, perform the operation, then inform the user. Only ask if the changes look like intentional uncommitted work that may be lost.

### Environment Preflight
Before any long-running run (extraction, `--iterate`, rendering, comparison) verify the environment FIRST so it doesn't fail 15 minutes in:
- Python venv resolves (`scripts/python/.venv`) and key deps import (librosa, demucs, basic-pitch)
- Node recorder built: `scripts/node/node_modules` present (`cd scripts/node && npm install`) and
  `scripts/node/dist/record-strudel-blackhole.js` exists (`npm run build`) — without them every render fails
- ML models are present (first run downloads ~1GB)
- Renders default to the offline renderer (`scripts/node/dist/render-strudel-offline.js`, needs only the Node build + Chromium from puppeteer). Only for `MIDIGREP_RENDERER=blackhole` cross-checks: the BlackHole device exists and a Multi-Output Device is selected (`node dist/record-strudel-blackhole.js` will silently produce empty audio otherwise)
- For Ollama runs: `ollama serve` is up and the model is pulled
Surface a missing dependency immediately rather than letting the run fail partway through.

### Self-Review After Edits
After code or doc changes, run a self-review pass before declaring done. Verify: (1) claims in commit messages/docs match the actual diff, (2) no over-engineering beyond the ask, (3) similarity/eval numbers cited are from an actual run, not assumed. For substantive diffs, the `/self-review` skill launches a 4-agent audit.

### No Pre-Existing Issues
NO ISSUES ARE PRE-EXISTING. If you encounter ANY issue during development/testing — broken script, failing test, wrong similarity metric — it must be fixed, not worked around.

### Delegate to Domain Experts
Specialist standards live in the project agents under `.claude/agents/` (AWOS 1.5 no longer bundles domain experts; `/awos:hire` manages the roster). Delegate, don't reinvent:
- Go implementation → `golang-expert`
- Python (analysis, codegen, comparison) → `python-expert`
- Audio synthesis / DSP → `audio-dsp-expert`
- librosa / spectral / stem ML → `ml-audio-expert`
- Strudel pattern generation → `strudel-expert`
- Ollama / Claude / prompt work → `llm-expert` (and the `/prompt-engineering` skill)
- Music theory (keys, chords, arrangement) → `music-theory-expert`

### Context Document Maintenance
After meaningful changes to the pipeline (`internal/`, `scripts/python/`, `scripts/node/`), update the docs so they stay accurate:
1. **`llms.txt`** — concise (~100-line) project overview. Update when pipelines, modes, or key directories change.
2. **`llms-full.txt`** — comprehensive reference. Update with detailed changes: new scripts, flags, synthesis params, file paths.
3. **`CLAUDE.md`** — this file, for build/run instructions and architecture-level guidance.
4. **`context/product/architecture.md`** — when the stack, a pipeline stage, the render path or the
   testing stack changes (the `testing-expert` agent reads its Testing Stack section).
5. **The owning spec** under `context/spec/` — tick acceptance criteria only via `/awos:verify`;
   a behavior change that contradicts a spec is a *divergence* and amends the spec (`/fix-bug`).
Update triggers: new modes/genres, synthesis-parameter changes, new scripts, renderer changes, or similarity-metric changes.
The `docs-freshness` hook reminds you once per session when a pipeline file changes.

## CRITICAL PRINCIPLES - ZERO HARDCODING

**NEVER hardcode values. The AI must learn and generate everything.**

1. **No hardcoded gains** - AI analyzes frequency bands and generates gain values
2. **No hardcoded filters** - AI determines hpf/lpf based on spectral analysis
3. **No hardcoded effects** - AI learns when to use crush, room, delay, etc.
4. **No magic numbers** - Every parameter must come from analysis or AI decision

**Why:** Hardcoding for one track doesn't help any other track. The system must work for ANY audio input by learning and adapting, not by being tuned to specific test files.

**How it works:**
1. **AI Audio Analysis** (`analyze_synth_params.py`):
   - Analyzes original melodic stem for transients, spectral envelope, harmonics
   - Extracts BPM, waveform suggestions, filter cutoffs, gain ratios
   - Generates JSON synthesis config with per-voice parameters
2. **Dynamic Synthesis** (Node.js renderer):
   - Reads AI-generated config for envelope, filters, waveform per voice
   - Uses saw waveform for mid-heavy content (harmonics fill spectrum)
   - Adjusts master HPF based on original's bass content
3. **Comparison & Iteration**:
   - Compare rendered audio to melodic stem
   - Measure frequency bands, energy, brightness
   - AI analyzes differences and generates new parameters
   - Store learnings in ClickHouse for future tracks

**Current state (2027-01-01; source of truth `eval/thresholds.yaml` `modes:` + `eval/datasets/reference_tracks.yaml`):**
four brazilian_funk reference tracks (Regime CLT, VAGABUNDO NÃO NAMORA, Dumb Blond Bitches, Automotivo XM), each built in
both modes on the seeded offline renderer, scored against `instrumental.wav` with a different-song `--control`. Floors =
round(min over the tracks − 0.02, 2): sample-instrument **0.88 / 0.87** (binding: VAGABUNDO v014, 0.8987 / 0.8907),
synth **0.80 / 0.79** (binding: Dumb Blond Bitches v011, 0.8230 / 0.8071). Quote
numbers from those files, never from memory.

**History — the lessons that still bind (details: `git log`, `context/fix-log-*.md`, the comments in `thresholds.yaml`):**
- **Score rescaled 2026-10-18 (PR #19).** The time-averaged score could not tell the song apart (VAGABUNDO: our render
  0.932, a DIFFERENT song 0.876, the drums stem alone 0.775). `overall_similarity` = 0.5 × static + 0.5 ×
  `temporal_similarity`, and the gate requires beating a different same-genre song by 0.02 (`margin_over_chance`).
  Every earlier number is on the old scale (`static_similarity`).
- **Three defects under the score, fixed 2026-10-19 (PR #20):** the tempo was a librosa tempogram BIN (now
  phase-coherence-refined on the drums stem, `tempo_refine.py`); BlackHole renders were ~2.5 semitones flat (offline
  renderer is the default); the stem instruments were 100 ms grains with wrong pitch labels (now one grain per transcribed
  note, `pitched_grains.py`, every sample re-measured — pyin, harmonic-salience fallback for polyphonic stems, explicit
  octave rejection — before it enters `samples.json`, `instruments/verification.json`).
- **Vocals are never generated** (owner decision 2026-10-19): no vocal voice/instrument/knob; every score — incl. the
  control — is against `instrumental.wav` (bass + drums + melodic, `pipeline_helpers.py instrumental`).
- **Alignment one bar off (PR #21):** the onset envelope is bar-periodic, so the ±1-bar search could lock one bar off.
  The onset-best true local maximum stays unless it is tied with a bar-aliased or statistically indistinguishable
  candidate AND the whole-excerpt chroma trajectory separates them by > 1 standard error;
  `comparison.temporal.lag_candidates` (and `chance.lag_candidates`) record the runner-up, nulls for unscorable.
- **Replay is not a result:** v023 (2026-06-30) scored 93.8% / 95.9% because its vocal voice was a full-stem replay
  (`values.md` A1); `editability_check.py` fails it and `compare_audio.py --strudel` refuses to score it.
- (old scale, history) **Second reference track (2026-10-10, spec 004):** "VAGABUNDO NÃO NAMORA" (Christopher Luz, 129.2 BPM C# minor, CLAP brazilian_funk 0.50) through the one-command driver `scripts/editable-pipeline.sh` (every promoted `vNNN/` also gets `report.html`, render/iteration stems, `stem_comparison.json`, `iterations.json` from stage 10): sample-instrument **93.2% overall / 92.2% section-aware** (`v004`, PASS), synth **93.9% / 87.2%** (`v007`, PASS; the first synth run `v003` scored 72.1% / 75.2% with worst band 30.07% — a recorded shortfall: one render with the sample-instrument knobs — fix #11 gave synth its own calibration pass, see below), both `editability: pass`, tempo 1.000. The first sample-instrument run (`v002`) scored 92.8% / 87.2% and FAILED the 0.90 section floor; fix #10 found the cause in the per-window data (bass/lead balance flipping across sections under one global knob set) and added a measured per-bar correction (`calibrate_dynamic.py --env-correction-out` → `generate_dynamic_strudel.py --env-correction`) — same knobs, floors unchanged, +5 points section-aware. Lesson: floors set from one track are not generalization evidence; the dataset now has two tracks and per-window diagnostics.
- **Floors set from one track are not generalization evidence:** the second track (spec 004) first failed the section
  floor; fix #10 (PR #16) added a measured per-bar correction (`calibrate_dynamic.py --env-correction-out` →
  `generate_dynamic_strudel.py --env-correction`). Synth mode needs its own calibration pass (fix #11, PR #18) — one
  render with the sample-instrument knobs scored far lower.
- **Invalid history:** numbers measured before the Jun-2026 recorder tempo fix were on ~25%-sped-up audio; the Feb-2026
  90%+ numbers were inflated by a cosine bug.

**Target:** 80%+ similarity across all genres through AI learning, not hardcoding

**Data-driven mix calibration (Jun 2026):** `scripts/python/calibrate_dynamic.py` +
`scripts/auto-calibrate.sh` close the generate→render→compare→calibrate loop that was previously
hand-tuned. The calibrator maps a render's measured `comparison.json` to the generator's tuning
knobs (sub-gain/bass-mult/cal-lead/lead-lpf/hat-gain/master-gain), each a damped (sqrt) clamped
proportional correction of an observed band/centroid ratio. Two non-obvious lessons baked in:
(1) drive the brightness lever off the spectral CENTROID, not the high bands — at ~1% magnitude
those bands are swamped by demucs bleed/noise and pinned lead-lpf while the mix was clearly dull;
(2) when lead-lpf maxes out and the mix is still dark, the missing brightness is in the DRUMS —
raise a steady TR808 hat layer (`--hat-gain`), which lifted brightness 70%→91% and overall
89.8%→92.6% in one step (the extracted lead sample is inherently darker than the original).
Synth mode adds spectral-placement fixes (bug #11): at generation `partial_register.py` measures where the original stem's strongest partial sits relative to the transcribed fundamentals and transposes a fundamental-dominant palette voice (reference = a track-independent chromatic sweep of the sound, `probe_sound_register.py`; the shift is bounded by floor(original) so the shifted fundamental never exceeds the original's dominant partial) so its energy leaves low_mid; the calibrator adds synth-only `lead-hpf`/`bass-lpf` levers (one per step, bounded by the note material and `compare_audio.FREQ_BANDS`), a vocal-gain hold, a hat overshoot back-off, and `auto-calibrate.sh` selects BEST by margin to the gate floors.

**Sub/bass split as a fraction (2026-11-13, `calibrate_dynamic.sub_split_step`, `generate_dynamic_strudel.py --sub-up f`):** the sine
layer under the bass is two sines from the same notes - at the note (energy 1-f, feeds sub_bass) and an octave up with the low-pass
x2 (energy f, feeds bass); f in [0,1] replaces the binary octave (f = 0 / 1 emit the old single-sine rows byte for byte; old
0/1 params, tsv rows and calibration-memory rows read as f = 0 / 1). The calibrator sets f from the measured sub_bass:bass split of
the mix (share to move over the share the layer can carry: bounded by the donor band's share cold, a measured secant once the
parent render differed in f alone); the gains hold while f moves; no lock, no ceiling on `bass_mult` (per-step bounds only);
the generator reports `sub_up_max` = 0 when it refused the up sine. ClickHouse `sub_up` is Float64 (migration 7).
A step that moves f moves no other lever (cal-lead, hats, lead-lpf, bass-lpf, lead-hpf held): in the first version f moved with
the hats (high share 1.0 -> 3.6 % vs 0.6 %) and the score fell although f alone gained (Sem Aliança A/B: f 0.6 alone 0.737 ->
0.765). The loop never moves `master_gain` (the score is level-invariant; loudness is `mix_dynamics.py`'s job): its old nudge
clamped to [0.4, 0.78] and pulled a warm-started 2.3 down. In synth, the bass layer (`bass_mult`) moves only when the MIX low end
(sub_bass+bass share ratio) is outside the share dead band AND agrees in direction with the bass-solo step - the solo ratio of a
synth bass read 6-15x under while the mix low end matched within a point, and doubling bass_mult cost Regime 0.909 -> 0.834.

**Kick boom (2026-11-14, `scripts/python/kick_boom.py`, synth only):** a tuned 808 kick whose tone rings through the beat is
filed under drums by Demucs; the synth palette's drum-machine bd is short and higher (Sem Aliança: stem tone 45 Hz at 0.74 of
its peak power at the beat's end vs the TR808 bd at 54 Hz / 0.13; render sub_bass 36 % vs 64 % in the boom bars). Per bar, in
stage 3c's band (one-beat HPSS below twice the bass register top), a bar where the sustained part beats the percussive one
and the bass gate would call it present gets its pitch (strongest bin above the analysis floor, fractional MIDI) and level
(over the bass stem's median active level). Its pitch stays put while the bass moves, so it is not a bass (3c leaves it;
when 3c moved a part, the view's drums no longer hold it). The generator plays channel `KICK_BOOM` (drums group): a sine on
the detected kicks held to the next hit, level x the sub sine's base gain x `--kick-boom-scale` (KB). KB is the 10th
calibration knob (`--start "... SU [KB] [stem|off]"`, ClickHouse `kick_boom`, migration 8; 0 = no boom = old pieces byte for
byte): the calibrator sets it to sqrt(render / original power over sub_bass + bass) of the bass voice alone (`bass_solo.py`,
the fraction of its stem the bass sines render at; f-invariant), held on a split step. Sem: measured 0.35, hand sweep
peaked at 0.3; synth 0.757 -> 0.794 / 0.714 -> 0.770 (gate PASS). Hats are never raised while the mix `high` share is
already above `SHARE_DEAD_BAND` x the original's (the >= 7000 lead-lpf path had no such guard; it cost Sem 0.770 -> 0.714).

**Synth drums: tuned kick + drum low-pass (2026-11-15, `drum_pitch.py`, `calibrate_dynamic.py --drum-lpf`):** Tatuagem No
Pescoço: Demucs filed the whole low end under drums (bass stem 0.003 of the drums' low band) - a tuned 808 KICK, tail
35.2 Hz, played by the RolandTR808 bd at 47.3 Hz; 80 % of the mix chroma energy is below 130 Hz (chroma_corr 0.43).
(1) The per-hit `.speed()` that `drum_pitch.hit_ratios` wrote against an extracted one-shot now also runs in bank mode,
against the palette bank's kick as the ENGINE renders it (`drum_pitch.py probe <bank>` -> `data/drum_shots/<bank>_bd.wav`,
committed; a bank never probed warns and plays untuned). For a library one-shot the unread hits take the class's common
reading (`fill`): "as it is" would be a pitch the stem never sounds; extracted kits are unchanged. One step from the best
knobs: Tatuagem 0.7711 -> 0.7851, references within noise. (2) The drum machine's hats/snares lit `high` at 1.6 % vs
0.26 % with the lead low-pass at its floor: DL, the 11th calibration knob (`--start "... SU KB DL [stem|off]"`, ClickHouse
`drum_lpf`, migration 9; 0 = open), is a low-pass on the synth drum stack. It closes by a damped sqrt step of the mix `high`
share ratio (at most an octave, floor = bottom of high_mid, open = top of the scored range) when `high` is above
`SHARE_DEAD_BAND` x the original's, no hat layer is up and lead-lpf stood still; it opens again when `high` reads dark;
hats are never raised under a closed DL; held on a split step; a neighbour's DL is never copied. By hand at 3 kHz: 0.770
-> 0.792. References' `high` sits inside the dead band (Regime too dark), so the lever stays shut there.

**Tempo match, lead articulation, hat layer (2026-11-16, BibiBabydoll Melhor Sobrar synth):** (1) `compare_audio.tempo_match`
also compares the RAW beat-tracker reads (x1/x2/x0.5): `correct_octave_error` mapped the original's 152 to 101.3 and the render's
76 to 114, tempo 0.167 for a render at the right tempo (-> 1.0; 27 other pieces unchanged). (2) LC, the 12th knob
(`--lead-clip`, 0 = `melodic_shape.LEAD_CLIP_DEFAULT`; ClickHouse `lead_clip`, migration 10): the melodic solo now runs in synth
too, and only its articulation (`melodic_solo.articulation`: energy-equivalent note duration in the stem's onset windows)
moves the lead `.clip()` (x clamp(r, 0.5, 2), outside `SHARE_DEAD_BAND`; references read 0.78-1.05 and hold). A global
clip by hand (0.5) cost the references 0.007-0.026 - hence a measured per-track lever. (3) The hat layer
`s("hh*8").gain(g)` sat inside the drum stack, whose `.gain()` replaces it (last wins): hat_gain 0.18/0.36/0.6 rendered
identically. `hat_layer()` plays the stem's detected hh hits with the level in the velocity (sqrt(energy x 8 / hits per
bar)); the calibrator raises it from at least 1 unit. Melhor at 150 BPM (the 112.5 stamp held 150-BPM quarters as 3
sixteenths): trial 0.8036 / 0.762 FAIL -> 0.814 / 0.787 PASS. (4) A track's own memory rows at ANOTHER tempo are no warm
start (`calibration_memory.same_tempo`: one tempogram bin at x1/x2/x0.5): the real track's 112.5 best seeded cal1 at 0.661 and
ended 0.774 FAIL on the very stems the trial passed with. (5) `diagnose.tempo_check` accepts the raw beat read too (it
flagged two false tempo REDs on that piece).

**The song's beat grid (`scripts/python/grid_view.py`):** the 16th grid starts at t = 0; a song whose beat does not
(SOLTEIRA: 54 ms of a 115 ms step on drums, bass and melodic) rounded every note to either neighbour, and only the drum
slots were phase-corrected (`.late()`), so drums and pitched voices also sounded half a step apart. The generator now
measures everything on a temporary view of stems / MIDI / bass f0 with the drum hits' phase removed and plays EVERY
voice `.late()` by it; stem attacks are detected on the whole stem and shifted (`StemEvidence.shift`: cut audio hides
its first attack and re-scales the onset detector). Same knobs, offline renders: sample-instrument 0.814 -> 0.829,
synth 0.796 -> 0.810, mix onset_f1 0.69 -> 0.75 / 0.63 -> 0.75. Calibrated (mac-b, 2026-12-29): SOLTEIRA sample-instrument
0.814 / 0.812 -> 0.837 / 0.840 (FAIL, floor 0.85), synth 0.797 / 0.815 -> 0.826 / 0.842; the four references within
calibration noise of main (Regime, Dumb Blond Bitches synth higher). With it `calibrate_loop.next_step`: a step that moved
ONLY the sub/bass split (`--sub-up`) and is flat spends neither PATIENCE nor the warm-start cap (two/three such steps had
stopped SOLTEIRA synth with lead-lpf 3500 and brightness 0.57); a regressing one counts, MAX_ITERS bounds them.
The stage-3c view links the track's other stems RELATIVELY (`stem_repair.py`): an absolute link dangled on the second
Mac and the lead was generated without its melodic measurements (cal1 0.787 instead of 0.829).

**Tatuagem's bass REDs were a scoring artefact (2027-01-01):** it has no bass part (bass.wav -60 dB); stage 3c moves only
its double kicks (`bd ~ bd ~`, 22 of 300 steps, which the one-beat HPSS reads as sustained) into the view's bass, and six
bass components averaged the silence around them. Muting that bass voice gains only +0.003 / +0.004 (synth +0.001), so the
generator is unchanged. Measured and rejected: one held f0 note (sample or sine) in the moved steps (<= +0.004 / +0.005);
no stage-3c view (-0.010: the drum gain envelope then counts a double kick twice, in the pattern and in the step RMS).

**Frame activity (2027-01-01, `compare_audio.gate_format_silence`, `compute_temporal_frames`):** a render frame that
was digitally silent was skipped by mel/chroma correlation, the same frame with 1-LSB noise counted at ~-0.08 (Enter bass
mel_corr 0.54 vs 0.96, false REDs), and dither also moved the centroid (brightness). Now: (1) `load_audio` makes every
analysis frame with RMS <= 1 LSB of 16-bit (the renders' format) digital silence; (2) frame-wise mel/chroma: silent on
both sides = nothing, on one side = 0; (3) frames are weighted by the loudness of the louder side in sones (x2 per +10 dB,
ISO 532). (3) is needed: a Demucs stem holds residue at ~-75 dBFS, above 1 LSB, and with the silence rule alone Enter bass
stayed at 0.57 (0.855 weighted). Scores on old and new code are not comparable (overall +0.002..+0.02 on 18 pieces).
Tests: `tests/test_temporal_activity.py`.

**Loudness stage (2026-10-20, `scripts/python/mix_dynamics.py`, run by `auto-calibrate.sh` after BEST):** the score is
level-invariant (`compare_audio.rms_normalize`), so renders sat 6-13 dB under the mastered instrumental with crest
17-18 dB vs ~10 and nobody saw it. One measured lever moves it: `--master-gain` onto the instrumental's RMS (up to 3
render rounds; kept only if RMS ±1 dB, crest ±1.5 dB and neither score drops more than `calibration_noise`; the unmixed
BEST stays otherwise; `--no-mix-dynamics` skips it; final gain in `best.master`). npm superdough 1.3.0 has NO master bus - the sum
is limited by full-scale clipping (0.5-1.5 % of samples clip, printed vs the original's share within 3 dB of its peak).
On an engine bundle that defines `setMasterLimiter`/`setMasterCompressor` (`MIDIGREP_STRUDEL_BUNDLE`, `renderer.py master-bus`)
a following master-bus stage (`mix_dynamics.py derive-bus`/`next-bus`) can replace the clipping with a measured limiter; it is
kept only if level, crest and ceiling match and the score holds.
Per-hap `.compressor` and per-layer tanh saturators were measured and do not bound the sum (see `mix_dynamics.py`);
per-stem share gains from the Demucs stems scored worse/inconsistent (bleed), so `mix_dynamics.py shares` only reports them.

**Bass filed under drums (2026-11-01, `scripts/python/stem_repair.py`, editable-pipeline stage 3c):** in intros/breaks Demucs
often puts the sustained 808 in `drums.wav` (Novinho: bass stem -59 dB, drums a held G1 at -11 dB), so the generator muted
the bass and played the kick louder there. Stage 3c moves the harmonic (one-beat HPSS) low band of the drums to the bass
only in the envelope steps the generator plays silent, into a view `.pipeline/stems/` that `auto-calibrate.sh --gen-stems`
hands to the generator and the bass-alone measurement; `--stems` stays the track (identity, memory, the instrumental
reference, the pack). bass+drums is unchanged, so the score's reference is too.
Rule v3 (2026-11-08): a step moves where the bass does not carry the low end - the generator's gate plays it silent, OR in the
same band the bass stem is under that gate's `silence` fraction of the drums' sustained part (BibiBabydoll: vocal bleed at
250-500 Hz made the full-band gate call the bass present; 48% -> 84% of the 808 moved, sample-instrument 0.611 -> 0.744). It
is a fraction, not "quieter than the drums": a playing bass under a ringing kick body (Dumb Blond Bitches, bass ~0.44 of it)
must stay - moving the body doubled the kick (-0.009 / -0.013). `bass_shape.repitch_contradicted` also gives a written bass
note the stem's f0 pitch when the f0 AND the chroma contradict it (VEM CÁ: Basic Pitch wrote the 808's 3rd harmonic, a fifth
too high after octave folding; 21% of its notes, 1-2% on the references; sample-instrument 0.637 -> 0.790). When 3c moved
anything, the bass PART comes from the view too (2026-11-08): its `bass.wav` is transcribed into `.pipeline/stems/bass.mid`
(the generator's `--bass-midi`, auto-calibrate picks it) and stage 5 cuts the bass instrument from it (retrained when its
source changes, `models/<snd>_bass/.source`). Before, BibiBabydoll's bass voice played the notes of the bass stem's vocal
bleed with grains of that bleed while the 808 sat in the view (render bass chroma vs the stem 0.008).

**Separator opt-in (2026-12-31, `MIDIGREP_SEPARATOR=roformer-sw`):** stage 1 can use BS-RoFormer SW
(`separate_roformer.py`, model in `roformer_worker.py`, own venv `scripts/python/.venv-roformer` from
`requirements-roformer.txt`: numpy 2 / torch 2.13 cannot live in the pipeline venv). Demucs stays the default and
`separate.py` is untouched, so cached Demucs stems keep their key (the other separator has its own). Measured on 5 tracks:
cleaner stems on synthetic ground truth (instrumental SDR +3..+5 dB over Demucs), full pipeline mostly lower - not a default.
An extracted track keeps its stems (stage 1 skips); the flag takes effect on a new extraction.

**Rejected instrument (2026-12-31):** a part whose transcription yields no pitch-verifiable sample (SW Tatuagem: -67 dB
bass view, 675 notes of noise, one grain) is listed in `instruments/verification.json` `rejected`; `build_instruments.py`
leaves it out and the generator writes no voice for it, like a stem with no notes. It stops the run only if no part is left.

**Self-diagnosis (2026-11-08, `scripts/python/diagnose.py`, editable-pipeline stage 12):** never report a run by its overall
score alone (owner: BibiBabydoll was reported while `tempo_similarity` sat at 0.17). Every score component of the mix and of
each stem is compared with the range the reference tracks reach in the same mode (`eval/datasets/reference_metrics.json`,
committed, rewritten by `diagnose.py record-refs <vNNN>...` whenever the references are rebuilt); a component below every
reference by more than `calibration_noise` is RED, ranked by its cost in the overall score (`compare_audio.STATIC_WEIGHTS` /
`TEMPORAL_COMPONENTS` / `STATIC_SHARE`). The tempo stamp is cross-checked against the original's and the render's measured
tempo (one tempogram bin, x1/x2/x0.5) and its confidence against the references' lowest. Worst sections name the component
that drags them. Writes `vNNN/diagnosis.json`; the summary carries `runs[].diagnosis` and `red_flags`. Audio is read only to
skip stems that are not a part of the song (`absent_stems`: whole-file RMS under the gate's `silence` fraction of the
loudest stem, or - 2027-01-01 - fewer than that fraction of the beats reaching it).
`diagnose.py table <summary.json>...` prints a batch with its flags - report batches from it. Per-stem metrics are judged against the
original each render stem was compared with: when stage 3c made a view, stage 10 compares the render's bass/drums with the
VIEW's stems (`report --stems-view`, recorded in `vNNN/stem_sources.json`, track-relative) - before, BibiBabydoll's render
bass (the moved 808) was scored against the track's bass.wav (vocal bleed) and showed 13 false RED bass flags.

**Listening EQ profile (2026-11-13, `scripts/python/eq_profile.py`, editable-pipeline stage 9b):** every promoted `vNNN/output.strudel`
carries one `// @eq-profile {json}` line (and `vNNN/eq_profile.json`) for the owner's Strudel player's 10-band EQ: per octave band, original
`instrumental.wav` dB minus render dB (rms-normalised, Welch, `compare_audio.load_audio`), loudness-matched, clamped to +-24 dB; cuts only on a
measured cliff; `preset` from `metadata.json` genre (null when uncertain). Inserted into the promoted copy only; a failure never fails the run.

**Disk budget (2026-11-08, `scripts/python/cache_budget.py`, editable-pipeline preflight + stage 13):** `.cache` once reached
42 GB and swap filled the rest; the owner deleted ~70 GB by hand. Before a run: prune to `MIDIGREP_CACHE_BUDGET_GB` (default
25) and refuse (exit) when free disk < the largest growth a run has shown (`.cache/runlogs/disk_growth.json`) + RAM size (swap
headroom). After a run: record the growth, prune. Tiers, cheapest loss first: calibration iteration renders (always; `best.wav`
stays - stage 7's skip key), unprotected vNNN (protected = newest + best per mode + versions `reference_tracks.yaml` pins), the
report sources of non-newest protected pieces (`render_<stem>.wav`, `iterations/`, `embed/` - `report.html` embeds them), the
compare/sample caches (LRU), stage-3c views. Preflight prunes by the disk shortfall too, not only to the budget (2026-11-18: a cache under its
budget on a disk 0.0 GB short stopped an autopilot batch with 3.8 GB regenerable). Stems, metadata, `sample_pack/` and calibration memory are never deleted; a track a
run holds (`.pipeline/running.pid`) is skipped. `cache_budget.py report` shows the sizes.

**Bass voice level (2026-10-23, `scripts/python/bass_solo.py`, run by `auto-calibrate.sh` every iteration):** the
bass layers used to follow whole-mix band shares that the kick also fills (VAGABUNDO: mix sub share matched while the bass
voice alone was 8.5 dB under its stem, 20-45 Hz -14 dB, and the loop lowered bass-mult). Now the BASS channel is rendered
alone (one extra full-length offline render per iteration, same `-d` as the mix render; the melodic solo adds a second on sample-instrument) and its absolute band power vs the bass stem (x master-gain^2) sets bass-mult (`--bass-solo`; full sqrt step,
bounded 0.5-2x); sub-gain stays on the mix shares (both layers feed 60-250 Hz). `AC_BSOLO=off` skips it.

**Melodic voice level + brightness (2026-10-23, `scripts/python/melodic_solo.py`, run by `auto-calibrate.sh` every
sample-instrument iteration):** the LEAD+CHORDS channels are rendered alone and compared to `melodic.wav` (absolute low_mid+mid
power x master-gain^2, and spectral centroid). cal-lead takes the full sqrt step (bounded 0.5-2x) from that body level and
lead-lpf follows the voices' own centroid, instead of whole-mix shares the bass/kick/hats also fill (VAGABUNDO: voices 7-9 dB
under the stem at 200 Hz-1.3 kHz). The sampled lead/chord high-pass is now derived (the lowest fundamental played, `sample_lead_hpf`),
not a fixed 300 Hz. `AC_MSOLO=off` skips it.

**Riff re-strikes + loops only for long notes (2026-12-29, sample-instrument; `melodic_shape.pitch_reattacks`,
`bass_shape.grain_seconds`):** owner: SOLTEIRA "does not sound like SOLTEIRA". Its riff is a 16th-note D6/G6 figure under
vocal bleed; the stem-wide onset detector saw no onset, so the lead was 2-4 long notes per bar (or silence), and its grain
loops (1-10 ms at these pitches) froze them into a buzz. Now a written pitch is struck again when the transcriber starts
it there, its own semitone band rises and the band is tonal (both Otsu over the track's triggers), and a lead grain
loops only for a note longer than the grain (`leadGrain`). Single renders from each best's knobs, melodic voices alone vs
the melodic stem (envelope / mel): SOLTEIRA 0.78/0.58 -> 0.86/0.61, Regime 0.72/0.875 -> 0.75/0.88, VAGABUNDO 0.86/0.68 ->
0.89/0.76, Dumb 0.73/0.68 -> 0.79/0.71, Taka 0.77/0.74 -> 0.78/0.74; full-mix overall within noise (-0.006 .. +0.001).
The melodic onset F1 falls on all five (the detector does not see the re-strikes). Rejected: dropping every lead loop
(references -0.010), dropping bass-register notes from the lead (VAGABUNDO -0.008). Synth mode is unchanged.
Full pipeline, SOLTEIRA sample-instrument: v006 0.8366 / 0.8400 -> v008 0.8410 / 0.8435 (section floor cleared, overall
0.009 short; the change is within calibration noise). A longer kick one-shot was also rejected (Dumb Blond Bitches -0.005).

**Re-strike rise and fallback drum hits (2026-12-30):** the first re-strike rule asked for a fixed 6 dB band rise, which
66-90 % of ALL written triggers pass (the track's own Otsu splits are 13-24 dB); the false strikes dropped the melodic
stem's onset F1 on the four references and SOLTEIRA. With the split (single renders from each best's knobs,
sample-instrument) melodic onset F1 SOLTEIRA 0.74 -> 0.80, Regime 0.59 -> 0.66, VAGABUNDO 0.62 -> 0.65, Dumb 0.74 -> 0.80,
Taka 0.86 -> 0.89, at a lower melodic envelope corr (-0.01 .. -0.05); only partly back to the pre-re-strike values (no
re-strikes at all: 0.67-0.90, envelope lower still; re-strikes without their attack: the same). Dropping `leadGrain` was
measured too and does not move the onsets. `detect_drums_bands.py` v3: the loud-bar fallback reads the WHOLE stem's
onsets - run on one bar it normalised to the bar's maximum and wrote 5-15 hits into held or quiet bars (SOLTEIRA drums
solo onset F1 0.65 -> 0.71). Both together, full mix overall: -0.001 .. +0.005, synth -0.000 .. +0.002.

**Per-note bass level (2026-12-30, `scripts/python/bass_dynamics.py`):** every written bass note played at the voice gain x
a per-beat envelope while the stem's notes differ (SOLTEIRA: render/stem per note -3.8 .. +7.1 dB, 5th..95th percentile).
Closed loop on the bass-alone render the calibrator already makes: the generator's summary lists the note windows
(`bass_notes`, `bass_sig`), `bass_solo.py measure --notes` reads rms(stem) / rms(solo) per note, `calibrate_dynamic.py`
composes the median-normalised ratios into the env-correction JSON (`bass_notes`, bounded to the env clamp) and the next
piece writes them as `bassVel` / `bassLegatoVel` `.velocity()` arrays. The per-bar `bass` curve is held once notes exist
(one correction, not two); a correction measured on other material (`sig`: bass.mid + bpm + bars) never applies; the first
render of a track is byte-identical to before. `--bass-dynamics off` disables it. SOLTEIRA sample-instrument, full run:
0.8410 / 0.8435 -> 0.8478 / 0.8532 (floor 0.85 / 0.84: overall still 0.002 short), synth 0.8329 / 0.8420 -> 0.8469 / 0.8398.
References, full runs, main -> this branch (re-strikes + bass notes together), sample-instrument: Regime 0.9143 / 0.9057 ->
0.9164 / 0.9071, VAGABUNDO 0.8630 / 0.8538 -> 0.8703 / 0.8651, Dumb 0.8658 / 0.8716 -> 0.8723 / 0.8807, Taka 0.8861 /
0.8821 -> 0.8988 / 0.8950; all pass in both modes. Bass-stem envelope corr rose on all four (0.58..0.93 -> 0.87..0.96).
Open: mix onset_f1 fell on Regime (0.902 -> 0.845) and VAGABUNDO (0.656 -> 0.628).

**Synth lead timbre from the stem (2026-12-30, `scripts/python/synth_timbre.py`, `--lead-timbre stem|palette`):** owner:
SOLTEIRA synth is "a different song" (preset `gm_lead_2_sawtooth`). The synth lead/chords now play what `melodic.wav` sounds
like at the WRITTEN notes: harmonic k = its share of the note's power (median over notes, inter-harmonic level subtracted),
written as ONE stock oscillator (nearest family, level = power above harmonic 3) + sines on harmonics 1-3, plus `.noise()`
from the stem's noise share. No `.partials([..])`: the owner's player (strudel-client, superdough 1.2.5) has no custom
waveform. Single renders at each best synth knobs, palette -> measured (overall / section-aware): SOLTEIRA 0.847/0.841 ->
0.848/0.850, Regime 0.926/0.907 -> 0.923/0.906, VAGABUNDO 0.860/0.822 -> 0.865/0.832, Dumb 0.815/0.797 -> 0.812/0.803,
Taka 0.865/0.840 -> 0.881/0.862; mel_corr up on all five, brightness lower on four (knobs were tuned on the preset).
Rejected by measurement: measured partials on the BASS (all five lower, up to -0.13: the saw layer carries band balance)
and measured ADSR (onset_f1 -0.02..-0.14).

**Synth drum machine is a measured choice (2027-01-01, `scripts/python/drum_bank_trial.py`, run by `auto-calibrate.sh`
after BEST):** every synth piece played RolandTR808, the funk palette's first name. BEST is now rendered once per other
machine with a recorded kick (`data/drum_shots/<bank>_bd.wav`; the generator's `--drum-bank` tunes the kick against it)
and another machine is kept only when it gains more than `calibration_noise` overall, loses no more than that
section-aware and the gate does not turn PASS -> FAIL; `AC_DRUM_BANKS=off` skips (4 extra renders per synth run). Single
renders at best knobs, 6 tracks x 4 machines: Tatuagem 0.829 / 0.842 -> LinnDrum 0.848 / 0.859, Taka 0.882 / 0.863 ->
AkaiMPC60 0.889 / 0.871; VEM CÁ, Regime, VAGABUNDO, Dumb keep the 808 (others -0.006 .. -0.16). No spectrum shortcut
predicted it (TR909 / MPC60 matched Tatuagem's drum bands and scored 0.13-0.16 lower). Also measured and REJECTED for the
RED flags of Tatuagem / VEM CÁ: removing the synth lead high-pass (it fixes the melodic stem's band balance on Dumb Blond
Bitches, 0.39 -> 0.94, but the mix score does not move or falls, with the lead level rescaled too); high-passing the
extracted hh/sd one-shots (90 % of Tatuagem's "hh" one-shot is below 250 Hz: a kick; fixing it +0.003, VEM CÁ -0.003);
opening the sampled lead low-pass (brightness slightly lower).

**Wrong-note bass heads and foreign hits in kick variants (2027-01-02):** (1) a bass grain whose transcribed onset led the
stem's pitch change began with the previous note (SOLTEIRA a1: 0.15 s of F1, struck on every a1);
`pitched_grains.foreign_head_s` cuts a STEADY other pitch off the head, bass only (on a polyphonic lead pyin follows one
voice, then another: Regime -0.006). (2) A `bd` variant ran to the next KICK and replayed the hats/claps in between;
`drum_oneshots` now ends it at the next hit of another class after the hit's own body. Both, single renders at best knobs
(overall / section-aware), sample-instrument: SOLTEIRA 0.879/0.884 -> 0.884/0.891, Regime 0.929/0.920 -> 0.934/0.926,
VAGABUNDO, Dumb, Taka, VEM CÁ, Sem within noise; synth pieces byte-identical. SOLTEIRA gains a brightness RED (0.801).
Measured and rejected: sustain loops cut to whole periods of the sample (VAGABUNDO -0.0024), retuning samples to the
measured pitch (envelope fell), no loops (-0.029).

**Bass tuned to its stem (2027-01-02, `bass_shape.tune_notes`, `--bass-tune stem|off`, both modes):** an 808 need not sit on
the equal-tempered grid. VEM CÁ's riff sounds 0.6-1 semitone above the written notes (f0 33.6 under a written a1), so
the render's bass was flat of its own song (mix chroma_corr 0.699; the original bass stem in its place gives 0.94). Each
written bass note now carries the stem's offset (median f0 over the note, within `bass_register.PITCH_CLASS_TOL_ST`) in
the editable `bassTune` / `bassLegatoTune` arrays: the sine layer adds it to the pitch, the sample to its playback rate
(the same sample is picked). Single renders at best knobs (overall / section-aware), sample-instrument: VEM CÁ
0.8764/0.8877 -> 0.8820/0.8939 (chroma 0.75), Regime 0.9301/0.9211 -> 0.9269/0.9185, VAGABUNDO, Dumb, Taka, SOLTEIRA
within +-0.0015; synth: VEM CÁ +0.0075/+0.0066, VAGABUNDO +0.0078/+0.0072, the other four within noise. Measured and
rejected: also retuning the samples by their own measured pitch (VEM CÁ worse), one whole-bass offset (chroma 0.65),
sine-only or sample-only (smaller gain). Tolerance 1.5 / 2.0 st gains only +0.002 / +0.003 more on VEM CÁ.

**Several kick one-shots per track (2026-12-30, `drum_oneshots.cut_variants` / `assign_variants`, sample-instrument):** one
`bd.wav` cannot be an 808 kick whose pitch and timbre change by section. Stage 4 writes `drums/bd_vN.wav` +
`variants.json`: as many representative hits (medoids over band spectra) as there are while each still stands for >= 4
hits (3-19 on the eight measured tracks); the manifest lists them under `bd`, the pattern writes `bd:N` per hit, and the
per-hit `.speed()` above applies only to a track that keeps one kick. Short re-triggered one-shots, not loops. Single
renders at the best knobs, overall / section-aware: Sem 0.837/0.822 -> 0.879/0.872 (chroma 0.43 -> 0.72), Tatuagem
0.843/0.869 -> 0.878/0.903, Enter 0.838/0.829 -> 0.855/0.838, VEM CÁ 0.849/0.866 -> 0.863/0.875; references
Regime 0.920/0.912 -> 0.920/0.909, VAGABUNDO 0.876/0.871 -> 0.887/0.876, Dumb 0.870/0.880 -> 0.906/0.901, Taka
0.900/0.901 -> 0.901/0.898. Rejected by measurement: a smaller k at the match curve's knee (worse or within noise), and
variants for hh / sd (Sem -0.012). The same day's `sample-cache.ts` fix: a `http://localhost` pack is refetched by every
render (a rebuilt pack rendered within the cache TTL played the old one-shots).

**Several takes per lead pitch (2026-12-31, `pitched_grains.select_variants`, `multisample.py`, `--multisample auto|off`,
sample-instrument):** a pitch sample stood for every time the stem plays the pitch. Where the pitch sounds different
through the song the trainer now also writes further takes (the drum-variant rule: as many spectrum medoids as there are
while each stands for >= 4 usable grains; one note-long grain each, levelled to the main sample - the note's level stays
with the velocity patterns), samples.json lists `"note": [main, take 1, ...]`, and each written lead/chord note plays the
take closest to the stem there (`.n()` parallel to the note arrays, loop tables per take). Without `.n()` the piece is
main's byte for byte. Single renders from each best's knobs, instruments rebuilt from the same stems (overall /
section-aware, main -> takes): Regime 0.9211/0.9118 -> 0.9236/0.9157, VAGABUNDO 0.8880/0.8772 -> 0.8888/0.8819, Dumb
0.9074/0.9055 -> 0.9059/0.9038, Taka 0.9023/0.9003 -> 0.9041/0.9005, Sem 0.8896/0.8861 -> 0.8920/0.8903, Enter
0.8548/0.8370 -> 0.8531/0.8434, VEM CÁ 0.8652/0.8797 -> 0.8657/0.8798, SOLTEIRA 0.8495/0.8539 -> 0.8493/0.8540,
Tatuagem 0.8794/0.9036 -> 0.8783/0.9033. A SMALL gain: every overall delta is within noise, section-aware rose beyond
0.005 only on Enter; melodic-solo mel corr and MERT (not in the score) rose on all nine, melodic-solo envelope corr fell
on eight. Rejected: takes for the BASS too (Regime 0.9176/0.9092 with both, 0.9160/0.9050 bass only, vs 0.9211/0.9118);
the manifest lists no bass takes. Not yet run through the calibration loop.
Do not read solo-stem `mel_corr` as evidence on its own: on a mostly silent solo it moves with 1 LSB render noise (Sem's
bass solo, no bass change, renders within 2 LSB of each other: 0.687 vs 0.777, envelope_corr identical).

**Kick pitch chosen by spectrum match (2026-12-30, `drum_pitch._choose_by_match`, sample-instrument):** Sem Aliança no
Dedo's render drums had chroma -0.05 against the stem in whole sections: the merge of hit readings into one "common pitch"
took the scatter of unreadable hits for noise, so 301 of 321 kicks played the one-shot's 47.7 Hz where the stem sits at
53 Hz. Each hit of an extracted one-shot is now written at whichever measured pitch (common reading, 1, any pitch four
clean reads share, its own reading) makes the resampled one-shot match the hit's low-band spectrum best. Single renders at
best knobs, main -> fix (overall / section): Sem 0.835 / 0.812 -> 0.844 / 0.822 (chroma 0.42 -> 0.50), Tatuagem 0.853 /
0.875 -> 0.856 / 0.881, VAGABUNDO 0.871 / 0.866 -> 0.876 / 0.871; Enter, VEM CÁ, Regime, Dumb, Taka within noise. The
synth drum bank is unchanged. Rejected: merge only disagreeing reads (Dumb 0.870 -> 0.803 without the common retune),
free semitone template search (Dumb 0.803, Enter -0.008). Open: one one-shot per track cannot follow a kick whose timbre
changes by section; Enter/Tatuagem/VEM CÁ brightness (quiet frames: digital silence where the stem has hiss; Tatuagem's
drum highs).

**Effect dynamics (2026-12-31, `fx_automation.lpf_bars(close=True)`, `voice_dynamics.py`):** the lead/chord `.lpf` can
also close (`--fx-close auto`, OFF by default: brightness_similarity fell by up to 0.13 and Enter synth overall by 0.007): a
run of >= 4 bars darker than both the typical bar and the calibrated filter (beyond the noise) plays at the stem's own
bandwidth. After BEST, `auto-calibrate.sh` renders the drums and the lead/chords alone and writes a per-bar level
(env-correction `drums` / `lead`) on bars that differ from their stem beyond the noise; kept only if neither score drops more
than `calibration_noise` (`AC_VDYN=off` skips). Single renders at the best knobs on main after PR #75, default (both level curves,
closing off) vs none: the four references overall -0.0008..+0.0020, section -0.0042..+0.0027; Enter synth +0.0006 /
+0.0051; VEM CÁ synth section -0.0058 (drums -0.0023 and lead -0.0035 each inside the noise, together not) - the stage's
own keep rule drops the curves there. With closing on, Enter synth overall is -0.0073 from the filter alone. Measured and not added:
per-section duck depth (only Sem Aliança / Tatuagem differ; envelope_corr fell), reverb/delay send (0-10 free decays on a
whole melodic stem), drive (harmonic ratio moves beyond noise only on Dumb Blond Bitches / VAGABUNDO and nothing maps it to
a `.distort` amount without a render probe).

**Autopilot (2026-11-08, `scripts/python/autopilot.py`; owner: "the orchestrator is too dumb, absolutely unreliable"):**
`autopilot.py run` is how improvement batches run - not hand-picked tracks. One batch (one at a time, `autopilot.pid`):
the environment doctor (`doctor.py --fix`: venv imports, Node build, the renderer's Chromium (`~/.cache/puppeteer`; it must LAUNCH - on Node 26 puppeteer's unzip left a 180 KB app, so a truncated build is removed, reinstalled, and unpacked with `ditto` if puppeteer truncates it again), ffmpeg, `bin/clickhouse` on `.clickhouse/db` -
without it calibration memory silently returns nothing and every calibration starts cold -, `bin/midi-grep`, disk
preflight, RAM, Ollama) repairs what it can or stops the batch with the reason; QUEUE = non-reference tracks whose newest
piece fails its floor or carries a RED tempo flag, worst deficit first (`autopilot.py queue` prints it); each track runs,
then each REMEDY whose diagnosis applies (`Remedy` subclasses; `TempoRemedy`: the stamp at x4/3, x3/4, x3/2, x2/3,
refined, more phase-coherent than the stamp) is TRIED on a throw-away copy (`<track> ~trial <label>`, stems symlinked,
`--local`) and adopted on the real track only when the trial's mean overall beats the run's by > `calibration_noise`.
Coherence alone never decides (Regime CLT, 0.91 at 135 BPM, is more coherent on the x5/4 grid). A track's crash is
recorded and the batch goes on; a failed run triggers the doctor and one retry when it repaired something. The
references run ONCE at the end as the regression check. Trials run `--local --no-visuals --no-iteration-stems` (only scores and the diagnosis are needed); each decision records,
per mode, the mix components the trial moved by more than the noise (`moved`, shown in the batch report - BibiBabydoll
at 150 BPM: sample-instrument tempo +0.60 while synth brightness -0.31, a mixed verdict the means hid). Every trial is appended to `.cache/runlogs/autopilot/remedies.jsonl`
(past winners are tried first); the batch writes `<time>.json` + `.md`. `editable-pipeline.sh --bpm B` decides a tempo
(`pipeline_helpers.py set-bpm`): it is recorded in the committed registry `eval/datasets/tempo_decisions.yaml`
(`tempo_decisions.py`; never for a `~trial` copy) and every later run re-applies it at stage 1b without `--bpm`
(`apply-decided-bpm`; registry > `metadata.json` `bpm_decided` > the extraction's estimate). Until 2026-11-18 the decision
lived only in `metadata.json`, which the Go cache rewrote whole on re-separation (now merged, `writeTrackMetadata`), so
restarts went back to the wrong tempo. A tempo change also voids what was calibrated at the old one: the synth seed from
`sample-instrument/best.params` needs matching `best.inputs`, own memory rows (warm start, lead fit) need `same_tempo`. Stage 7 now also
reruns when its INPUTS changed (`best.inputs`: bpm, drum hits, instruments manifest, stage-3c view) - before, a new bpm
or drum detector never reached a calibrated piece.

**Warm-start budget is conditional (2026-11-08, `calibrate_loop.effective_cap`):** a warm start (this track's recorded best
or the nearest track's) earns the short `WARM_ITERS` budget only while cal1 reproduces what its source scored (the
`promise`, `calibration_memory.py warm-start` 8th field) within `calibration_noise`; otherwise it is a new search and gets
`MAX_ITERS` (`--iters N` still wins). Also (2026-11-14): a step that beats cal1 beyond noise while the best still FAILS the
gate lifts the cap to `MAX_ITERS` (Sem Aliança synth: the cap stopped a moving search below the floor; 0.757 -> 0.7795). BibiBabydoll synth: a neighbour promised 0.762, cal1 scored 0.687, and 3 renders
ended with sub_bass/bass +14.6 / -15.3 points off - most failing tracks start from a neighbour.

**Feature-model warm start, synth (2027-01-01, `scripts/python/knob_model.py`):** a synth track without own history starts
from the per-knob median of the best knobs of the 5 nearest same-genre tracks (bpm, band shares and centroid of the
instrumental) instead of ONE neighbour's best; `sub_up` is predicted too, the other measured knobs start at 0. Source
`model`: short budget and `promise` (median of the five) like a neighbour. Own history still wins; fewer than 5 recorded
tracks, or `MIDIGREP_WARM_MODEL=0`, = the neighbour start. Measured on mac-b, 9 tracks, each left out of its own model,
memory off in both arms, neighbour -> model: cal1 mean 0.7726 -> 0.8085, best 0.8287 -> 0.8523 (worst track -0.003),
renders 6.2 -> 4.9; Tatuagem FAIL -> PASS. cal1 is not better on every track (SOLTEIRA 0.814 -> 0.735, best 0.826 ->
0.854). Sample-instrument keeps the neighbour start: best +0.002, same renders, Enter -0.010. The mode choice was made on
those same 9 tracks.

**Lead/chord filter automation (2026-12-30, `scripts/python/fx_automation.py`):** per bar and stem it measures the 99 %
occupied bandwidth (noise = how far two halves of a bar differ), free-decay T60 and onset autocorrelation
(`.pipeline/fx_state.json`, keyed by stem hash, bpm, bars). Only the melodic bandwidth is played, and only OPENING: a bar
wider than the median beyond twice the noise gets `.lpf` = static x bar / median as a per-bar pattern on lead and chords;
no bar goes below the calibrated static value; `--lead-lpf` scales the curve; nothing opens = the same bytes
(`--fx-automation off` for A/B). A fitted synth lead (`--lead-synth`) keeps its one cutoff. Following the original DOWN too (closing sweeps, SOLTEIRA's melodic stem sits at 1.2 kHz
in bars 8-12) was rejected: same knobs, all four references in both modes lost overall (up to -0.004) and brightness (up
to -0.08). Reverb, delay, pump and drive are NOT automated (SOLTEIRA's melodic stem has 5 free tails).

**Knob optimizer (2026-12-31, `scripts/python/optimize_knobs.py`; `auto-calibrate.sh --optimize N`,
`editable-pipeline.sh --optimize N`, OFF by default):** after the loop (and the shape / lead-fit trials), N more renders
search the knobs the calibrator moves (6 in sample-instrument, 11 in synth; `master_gain` held, the loudness stage runs
after and owns it) with a GP + trust region, bounded by the calibrator's own limits. A candidate replaces BEST only when
margin or overall beats it by more than `calibration_noise`, never PASS -> FAIL, and the mean of overall and
section-aware does not drop beyond noise; rows go to `<workdir>/optimize.tsv` and ClickHouse like steps. Measured with
30 renders from each track's best (before the loudness stage; overall / section-aware): Dumb Blond Bitches
sample-instrument 0.8704/0.8790 -> 0.8754/0.8822 and synth 0.8169/0.8036 -> 0.8262/0.8069, Regime CLT sample-instrument
0.9208/0.9141 -> 0.9260/0.9136; SOLTEIRA (both modes), Sem Aliança (both) and Regime synth found nothing beyond noise (their gains in
the search value were <= +0.003). The gain is nearly complete by 20-25 renders; 30 renders took 17-35 min beside another
pipeline run. Not yet run end to end inside editable-pipeline.sh (loudness stage after it). Picked by measurement on SOLTEIRA (40 renders): GP +0.0031, CMA-ES +0.0024, one-knob pattern search +0.0009.
**Reproducing a pipeline piece outside its track dir needs `.pipeline/*.json` too** (`bass_f0.json`; without it the
generator only WARNs and writes the legacy typed bass) - check the piece against `best.strudel` before comparing scores.

**Perceptual similarity, reported only (2026-12-31, `scripts/python/perceptual.py`, `compare_audio.py --perceptual`,
editable-pipeline stage 8):** `comparison.perceptual` = MERT-v1-95M layer 6, windows of 4 bars aligned by the compare's lag,
mean cosine over 0.5 s blocks minus `data/mert_center.json` (`raw` = uncentred). NOT in `overall_similarity`, the gate or the
RED flags (owner's decision); `diagnose.py` prints it. Why (owner: SOLTEIRA at 0.85 "is not recognisable"): on 9 tracks x 2
modes the score already ranked every render's own song first (SOLTEIRA 0.851 vs Dumb Blond Bitches 0.500), but a render with
ANOTHER track's lead stem over its own drums and bass lost only 0.26-0.31 of the own-vs-other-song gap; MERT lost 0.57-0.65
(own-vs-other separation in units of the cross-song spread: 8.9-10.4 vs score 4.4-4.9, temporal half 9.1-9.6). Layer chosen
on those same tracks (layers 3-6 behaved alike); no listening test beyond the one complaint. CLAP ranked 1 of 9 synth
renders first, chroma-CENS separated weakly - rejected. Measured values: own 0.43 (synth) / 0.54 (sample-instrument) on
average, another song at most 0.19. Model: `perceptual.py fetch` once per machine (~380 MB, pinned revision; ~2 GB peak RAM
for the whole compare, ~20 s); without it the field is `{"error": ...}` and nothing else changes.

**RAM guard (2026-11-08, `scripts/python/mem_guard.py`):** mistral-small (~14 GB) was loaded with ~6 GB available - 16.8
of 17 GB swap, the swap files ate the disk. Both Ollama calls (stage 1b `genre_text.py`, stage 11 visuals) wait up to
`MIDIGREP_MEM_WAIT_S` (600 s) for the model's own size (Ollama `/api/tags`) to be available, else skip with the reason
(no metadata verdict / fallback chain).

**Drum hits in a loud bar (2026-11-08, `detect_drums_bands.py` v2):** a bar the generator's gate calls loud never ends
with no hit - Creagina bars 4-7 / 34-35 held a pitched riff Demucs filed under drums, no band fired, the render was
digitally silent there. Such a bar's full-band onsets are kept, each as the band loudest relative to its own median hit
(one-shot proxy on Creagina: temporal 0.601 -> 0.640; no other track has such a bar). A locally adaptive threshold for
every band was measured and REJECTED (more hits, worse envelope on 3 of 4 tracks).

**Hydra visuals** (`scripts/python/visuals/`, spec 005; `cd scripts/python && .venv/bin/python -m visuals <track dir> [--version vNNN]`): a realistic scene painted by a self-hosted diffusion model (`--image-model`, default `stabilityai/sd-turbo` via diffusers on MPS) from a prompt the self-hosted Ollama model (`--ollama-model`, default `mistral-small`) writes from the measured track vision (metadata, CLAP scene/mood ranking of `instrumental.wav`, centroid, sections), animated by a Hydra chain whose controls (kick/snare/hat, bassHit/bassWave, leadHit/leadHue, chordDepth, energy) are queried live from the piece's own bar arrays at Strudel's clock. Writes `vNNN/visuals.strudel` (the piece + the Hydra block; `output.strudel` is untouched, no score changes), `visual.jpg`, `visuals.json`. `scripts/editable-pipeline.sh` runs it as stage 11 on every promoted piece, after all renders (`--no-visuals` skips; a failure is logged and recorded in the summary's `visuals`, it does not fail the run). The LLM chain must pass a whitelist and the headless check `scripts/node/dist/check-hydra.js` (scene luminance corr at layout scale - block means ~1/40 of the width - >= 0.5 against the scene zoomed as the chain shows it, every wired control moves, strongest-pulse quarter of frames moves >= 1.2x the weakest), else the fallback chain is used. The prompt shows no example chain (mistral-small copied it), only the shape, the piece's live controls and each colour step's unchanged value; the whitelist also rejects scroll*/modulateScroll* (Hydra wraps them: a seam), controls outside arrow functions, bare `PI` (not Math's in the REPL), a SOURCE in a number slot, a speed on the photo and a control in any argument Hydra multiplies by `time` (osc speed, osc frequency unless its speed is 0, noise offset, gradient/rotate speed: each hit jumped the waves by time x change, further the longer the piece played), and bounds those speeds to one pattern period per bar of the piece, with one LLM repair round on the errors. The check runs Hydra at the piece's own time (seconds played at each frame), as the REPL does. The scene is read through `scene` (src with mirrored edges, `hydra_code.SCENE_SOURCE`) zoomed by 1 + 2*MAX_WARP, so warps that add up past the margin show the same edge, never the opposite one. Ollama unloads after each answer (`keep_alive: 0`): mistral-small (~14 GB) beside the diffusion model filled swap on 24 GB and got runs killed.

**CRITICAL: Similarity Calculation Fix (Feb 2026)**
The old cosine-based frequency balance was HIDING massive errors (25% sub_bass, 20% mid differences showed as 95%!).
Now uses MAE (Mean Absolute Error) with per-band penalty:
- Weights: Freq Balance 40%, MFCC 20%, Energy 15%, Brightness 15%, Tempo/Chroma 5% each
- Penalty if any band is off by >15%
- Real scores: Electro Swing 67%, Russian Hip-Hop 59%

**Key implementation details:**
- Original audio (full mix) is used for AI synthesis analysis (proper frequency balance)
- `analyze_synth_params.py` extracts transients, spectrum, harmonics, tempo
- `synth_config.json` stores AI-derived BPM and tempo tolerance for comparison
- (the Node.js synthesis renderer that read `--config` was deleted in Jun 2026; renders are real Strudel now)
- Saw waveforms essential for mid-band content (sine only produces fundamental)
- Per-voice gain scaling from original frequency band analysis

## Project Overview

**MIDI-grep** is a Go CLI and web application that extracts musical content from audio files or YouTube videos and generates Strudel code for live coding.

### Core Pipelines

**Standard Mode** (note transcription - best for piano/melodic instruments):
```
Input (WAV/MP3/YouTube URL)
    ↓
Stem Separation (Demucs) → melodic/bass/drums/vocals stems
    ↓
Analysis (librosa) → BPM, Key detection
    ↓
Transcription (Basic Pitch) → MIDI notes
    ↓
Cleanup → Quantization, filtering
    ↓
Output → Strudel code (bar arrays + effect functions)
```

**Chord Mode** (chord detection - best for electronic/non-piano music):
```
Input (WAV/MP3/YouTube URL)
    ↓
Stem Separation (Demucs) → melodic stem
    ↓
Smart Analysis (librosa) → Tempo, Key, Chord progression, Sections
    ↓
Output → Strudel code (chord patterns + bass + drums)
```

**Brazilian Funk Mode** (auto-detected or `--brazilian-funk` - for funk carioca/phonk):
```
Input (WAV/MP3/YouTube URL)
    ↓
Stem Separation (Demucs) → for BPM/key detection only
    ↓
Analysis (librosa) → Tempo, Key
    ↓
Auto-Detection → BPM 125-155 + vocal-range notes + short durations + low bass
    ↓
Template Generation → Tamborzão drums + 808 bass + synth stabs
```

**Generative Mode** (RAVE neural synthesizers - for full creative control):
```
Input → Separated Stems
    ↓
Timbre Analysis (OpenL3/CLAP) → Embedding vector per stem
    ↓
Model Search → Find similar existing models (threshold: 88%)
    ↓
If no match: Train New Model
  - Granular (fast, minutes): Onset-based grain extraction
  - RAVE (quality, hours): Full neural network training
    ↓
GitHub Sync → Upload/download models for reuse
    ↓
Strudel Generation → note() control with trained models
```

This mode trains neural synthesizers that learn the "sound" of your track material,
enabling full note() control - edit any pitch, create new melodies, all sounding
like the original. Models are stored in a repository and reused across tracks.

**Sample-Pack Mode** (R2/localhost-hosted real-stem samples; `scripts/sample-pipeline.sh`, the predecessor of the editable
pipeline). Its `loops` mode REPLAYS per-bar audio and is forbidden as a deliverable (`values.md` A1); the percentages
below are old-scale. The editable pipeline reuses its pack builder (`build_sample_pack.py`) for one-shots and pitched samples only:
```
Input (URL) → Stems (Demucs)
    ↓
build_sample_pack.py → drum one-shots + pitched bass/melodic + RAW per-bar loops
                       (drums/bass/melodic/vocals) + strudel.json
    ↓
Host pack: localhost (proof) or Cloudflare R2 (upload_r2.py → public r2.dev/custom domain)
    ↓
generate_sample_strudel.py → samples.json (_base = host) + output_<mode>.strudel
    ↓
Strudel: await samples("<base>/samples.json"); plays the REAL audio → ~91% similar
```
Instead of synthesizing (≤72% ceiling), this reuses the original's actual audio as
Strudel samples, so the output is genuinely "quite similar". One command:
`scripts/sample-pipeline.sh --url <U> --prefix <id> --local` (or `--r2`).
**Two non-obvious rules:** (1) loops must be written RAW/un-normalized — per-bar
normalization flattens dynamics + inter-stem balance (reconstruction 99%→70%);
one-shots/pitched stay normalized. (2) Strudel's `samples(jsonUrl)` resolves
`_base` by raw `base+path` concat with NO trailing slash, and only accepts
array-valued entries — so the generated `samples.json` bakes an absolute `_base`
ending in `/` and emits every value (incl. one-shots) as single-element arrays.
R2 hosting needs `npx wrangler login` (or R2 S3 keys via env) — see
`scripts/python/upload_r2.py`. The Regime CLT pack lives in bucket `4cast` (account `503e92d7…`, prefix
`midi-grep/regime-clt`, public `pub-56831423….r2.dev`); set `CLOUDFLARE_ACCOUNT_ID` and pass `--remote` to
`wrangler r2 object …` — without `--remote` wrangler reads its LOCAL dev store and the bucket looks empty.

### Caching

All outputs are cached in `.cache/stems/{key}/` by URL or file hash:

```
.cache/stems/yt_VIDEO_ID/
├── melodic.wav            # Separated melodic stem (instruments)
├── drums.wav              # Separated drums stem
├── bass.wav               # Separated bass stem
├── vocals.wav             # Separated vocals stem
├── .version               # Cache version (script hash)
├── metadata.json          # track-level: title/url/video_id + (extraction) bpm, key, duration, genre_go; the stage-1b stamp adds genre/genre_basis/bpm_decided (the Go cache merges, never overwrites those)
└── v001/                  # Version directory
    ├── output.strudel     # Strudel code
    ├── metadata.json      # BPM, key, style, notes, etc.
    ├── render.wav         # Rendered audio preview
    ├── render_v*.wav      # Per-iteration render files
    ├── render_v*_melodic.mp3  # Per-iteration melodic stem
    ├── render_v*_drums.mp3    # Per-iteration drums stem
    ├── render_v*_bass.mp3     # Per-iteration bass stem
    ├── iterations.json    # Iteration manifest with stem paths
    ├── comparison.json    # Audio comparison data
    ├── comparison.png     # Combined comparison chart
    ├── chart_*.png        # Individual analysis charts
    ├── ai_params.json     # AI-suggested mix parameters
    ├── synth_config.json  # AI-derived synthesis config (BPM, tempo tolerance)
    └── report.html        # Self-contained HTML report
```

- **Editable pipeline** adds `original.wav`, `instrumental.wav`, `sample_pack/` (MIDI, drum bands, one-shots, `instruments/`)
  and `.pipeline/<mode>/` (calibration workdirs) to the track dir; its `vNNN/` holds `output.strudel`, `render.wav`,
  `comparison.json`, `metadata.json`, `env_correction.json` and the stage-10 report files
- **Stem cache**: Auto-invalidates when `separate.py` changes
- **Output versioning**: Each run creates new version (v001, v002, ...)
- **Metadata stored**: BPM, key, style, genre, notes, drum hits, timestamp

### Audio Rendering & AI Analysis

The `--render` flag renders the generated piece with the selected Strudel renderer (`scripts/python/renderer.py`:
the offline renderer by default, `--blackhole` = the recorder). A failed render leaves no render; no Python
approximation stands in (the old `render_audio.py` / `render_with_models.py` / `iterative_render.py` fallbacks were
not Strudel and were deleted 2026-11-01):

```bash
./bin/midi-grep extract --url "..." --render auto  # Save to cache
./bin/midi-grep extract --url "..." --render out.wav  # Custom path
```

**Node.js Strudel Renderer — REMOVED (Jun 2026):** `render-strudel-node.ts` (offline synthesis
emulating Strudel sounds, ~16% similarity vs the real engine) was deleted; its last references (and
`ai_learning_optimizer.py`, which tuned only its config) went 2026-11-01, and `internal/codegen` has a test that every
script the Go code names exists. (The `loop` MCP server no longer has a `recorder` option.)

**Offline Strudel Renderer (`scripts/node/src/render-strudel-offline.ts`) — DEFAULT since 2026-10-19:**
- Strudel's OWN export path (`renderPatternAudio` → `OfflineAudioContext`), i.e. the real superdough
  engine, not an emulation: `@strudel/web@1.3.0` (core 1.2.6, webaudio 1.3.0, superdough 1.3.0) +
  `@strudel/soundfonts@1.2.6` GM prebake + the site's sample maps, in headless Chromium.
- Sample-exact timing AND pitch (170 s click: period 0.4412 s exact, IOI std 0.0 ms), no audio device,
  150 s renders in ~20–35 s. Same CLI as the recorder: `node dist/render-strudel-offline.js in.strudel -o out.wav -d 150`.
- Non-obvious rules baked in: polyphony 4096 (the realtime cap of 128 silently drops most haps offline,
  where `currentTime` stays 0); chunked whole-cycle ~20 s / ≤1200-onset windows, each in a FRESH page
  (superdough pools nodes at module level, so a second OfflineAudioContext in one page fails); each chunk
  re-triggers the previous tail-length of haps as a discarded PRE-ROLL, so ringing tails, `cut` chokes and
  ducking cross the boundary like real playback, and haps get their ABSOLUTE cycle (LFO phase); the look-back is DERIVED per chunk from the piece (a one-shot with no clip/loop/release rings its whole slice - a 14 s snare needs 14 s, and a `.cut(n)` voice ends where the next same-group sample chokes it, `__rings` / `chunkMargins`), while a context ends only the effect tail past its window: a voice still ringing at the window end is carried by the next chunk's pre-roll (`--tail-seconds`/`--preroll-seconds` are the effect-tail / minimum floors; a failed ring estimate fails the render), and every orbit an earlier hap used is re-created at the chunk start so a `.duckorbit(n)` target exists as in continuous playback (a target no earlier hap used still fails loudly); renders are DETERMINISTIC (`determinism.ts`, injected before any bundle code in every page: a seeded `Math.random` re-seeded per buffer shape, so the reverb IR and noise fills match across chunks/orbits; worklet PRNGs seeded; the reverb IR is awaited before rendering; ducking is scheduled on the AudioParam timeline at trigger time instead of from an `onended` callback mid-render, which landed late and shallow; `MIDIGREP_RENDER_SEED`, `MIDIGREP_RENDER_DETERMINISTIC=0` = stock engine for A/B) - two renders differ by at most 1 LSB; the WAV is
  written atomically only after every check passes (a failed render leaves no file); a network outage is waited out with backoff up to `MIDIGREP_RENDER_NET_WAIT_S` (default 1800 s); `samples("url")` rewritten to single quotes (this bundle's transpiler turns "…"
  into mini-notation); crashed pages retried ×3; fails loudly on unloaded sounds, silence, frame/onset
  count mismatch, truncated tails.
- Render-quantum grid (2026-12-29, `alignPreFrames`): `.lfo` / `.env` run in worklets that read `currentTime`, which moves in 128-frame
  quanta; a hap off the grid starts its LFO phase / envelope clock up to 127 frames late, and how late depended on where the
  chunk's context origin sat (one window vs 2 s windows: max abs 2563 int16 for `.lfo`, 373 for `.env`). The origin (pre-roll +
  duck guard, now 896 frames) is rounded onto the 128-frame grid, so chunking no longer changes modulators (0 / 1 LSB).
- Parallel lanes (2026-12-30): the windows (10 s; 20 s sequential) render at once, one headless Chromium per lane (pages of one
  browser share the audio thread: 3.5x slower). `render-slots.ts` bounds lanes across ALL renders on the machine
  (`/tmp/midigrep-render-slots-<uid>`, min(cores - 2, RAM GB / 4); `MIDIGREP_RENDER_WORKERS` overrides); a lane keeps its slot
  while it has a browser. Lanes warm up while the first one plans. `MIDIGREP_RENDER_PARALLEL=0` = the old sequential render.
  Same output within 1 LSB at 5/7/10/15/40 s windows; shorter windows are also cheaper (ended voices stay connected until the
  context ends, so a window's cost grows faster than its length).
- Speed (2026-10-29): every non-local GET (sample packs, site sample maps, GM soundfonts) is served from an on-disk cache
  `.cache/render-samples/` (`sample-cache.ts`; puppeteer request interception; keyed by URL, body stored by sha256, atomic
  renames; a `http://localhost` pack is refetched by every render; otherwise fresh for `MIDIGREP_RENDER_SAMPLE_CACHE_TTL_S` = 600 s, then a conditional GET (ETag/Last-Modified) renews or replaces
  it; an unreachable upstream serves the cached copy, a never-fetched URL still waits out the outage; `MIDIGREP_RENDER_SAMPLE_CACHE=0`
  bypasses). A hang watchdog replaces the 15-minute protocolTimeout as the detector: a page call with no log line, no sample
  bytes and no page progress for 3x the time its audio length / the observed render speed predicts (floor 10 s,
  `MIDIGREP_RENDER_STALL_S` overrides) is killed and retried through the crash path (`[STALL]` / `[CRASH] ... page stalled`).
  Progress (2026-11-14) is the page's own counter `window.__progress` (each hap triggered, each orbit created, each byte slice,
  each second an OfflineAudioContext renders - a suspend/resume per second, samples unchanged), read by a 1 s probe that the page's
  main thread must answer; browser CPU (> 2 % of a core) counts only before the page's `__init` finished (loading) and in the
  bundle's own single pass. An idle hung browser + the probe sat at 1.3-2.8 % on this Mac, so the CPU rule alone found a hang
  after 13..925 s; now ~the limit. System sleep is not silence: the wall-vs-monotonic clock difference since the last progress
  is not counted (a 348 s clamshell sleep killed a render 2026-11-13).
- Selected everywhere by `MIDIGREP_RENDERER` (default `offline`; `blackhole` = the recorder below) —
  `scripts/python/renderer.py`, the shell drivers, the `loop` MCP server.

**Puppeteer BlackHole Recorder (`scripts/node/src/record-strudel-blackhole.ts`):** *(cross-check only —
KNOWN DEFECT: its raw capture loses ~12% of samples and the rate relabel that restores duration lowers
every pitch by ~2.3–2.7 semitones; sine probe: 59.25 Hz recorded for a written C#2 = 69.30 Hz. Every
BlackHole-scored number since Oct 2026 was on pitch-shifted audio. Its rate is now measured from
steady-state file growth (`capture-rate.ts`), which fixes the mean tempo but not the pitch or the ~5%
in-run drift.)*
- Records REAL Strudel playback using BlackHole virtual audio device
- Opens `https://strudel.dygy.app/embed` in browser, loads code, plays, records via ffmpeg
- **Runs invisibly** - browser hidden offscreen, doesn't steal focus
- **Setup required:**
  1. Install BlackHole: `brew install blackhole-2ch` (requires reboot)
  2. Create Multi-Output Device in Audio MIDI Setup (BlackHole + speakers)
  3. Set system audio output to Multi-Output Device
- **Usage:**
  ```bash
  node dist/record-strudel-blackhole.js input.strudel -o output.wav -d 30
  ```
- Records the real Strudel engine (not an emulation); timing is exact only with the Jun 2026 ffmpeg
  wallclock/aresample fix below
- Uses self-hosted Strudel at `strudel.dygy.app`

**Key implementation details:**
- `--autoplay-policy=no-user-gesture-required` bypasses gesture requirement
- Use default context (NOT incognito) - preserves sample cache
- **DO NOT use settings UI** - it doesn't actually route audio
- **DO use `setSinkId()` directly on AudioContext** - this works!
- `headless: false` required (Web Audio quirks in headless mode)
- **Code insertion:** Use `cmContent.cmView.view.dispatch({changes: {...}})` not textContent
- **setSinkId timing:** Must be AFTER clicking play (after superdough initializes)
- **TEMPO FIX (Jun 2026, CRITICAL):** avfoundation captures BlackHole's 48kHz stream with
  device-clock timestamps that don't track real time, so the recording came out ~25% FAST (136 BPM
  read as ~103). The ffmpeg capture MUST use `-use_wallclock_as_timestamps 1` (before `-i`) +
  `-af aresample=async=1` (before output) to restamp/resample to real time. Strudel itself is fine
  (AudioContext clock is real-time). All similarity numbers recorded before this fix were on
  sped-up audio. Output `-ar` does NOT fix it; input `-ar` before `-i` breaks avfoundation.
- **CAPTURE MODE (Oct 2026):** the recorder now captures the BlackHole stream RAW and corrects its
  speed ONCE by the measured samples/wall-clock ratio (`asetrate=<real rate>,aresample=44100`), because
  the Jun wall-clock+`aresample=async=1` path, while right long-term, inserted/dropped chunks whenever a
  buffer's stamp disagreed with its sample count: on a 170 s click train it left 61 inter-click gaps
  > 50 ms (IOI std 38 ms) vs 0 gaps (std 12 ms) raw. That jitter is why every beat tracker read the
  music renders at ~123 BPM although playback was at 136. The device's effective rate is run-dependent
  (0.80–0.89 × 48 kHz measured), hence per-run measurement. `MIDIGREP_CAPTURE=wallclock` restores the
  old path. Verify a capture chain change with a 170 s `s("bd*4")` click render: fitted period must be
  0.4412 s ± 0.3% and IOI std < 15 ms.
- **No programmatic stop/restart in the embed:** `window.stop()` doesn't stop, the play button
  loses its text after starting, and `ctx.state` is always 'running' — so a warm-up→restart pass
  is impossible. The recorder is single-pass (record, trim leading silence to anchor ~bar-0).

**Hidden window configuration:**
- Position: `--window-position=-32000,-32000` (far offscreen)
- Size: `--window-size=1,1` (minimal)
- AppleScript hides Chromium process visibility
- Background flags: `--disable-background-timer-throttling`, `--disable-backgrounding-occluded-windows`, `--disable-renderer-backgrounding`

**Key files:** `scripts/node/src/record-strudel-blackhole.ts`

**AI Parameter Suggestion (`scripts/python/audio_to_strudel_params.py`):**
- Analyzes original audio spectral/dynamic characteristics
- Suggests optimal Strudel effect parameters (filters, compression, reverb)
- Feeds back into renderer for AI-driven mix balance

**Pattern Thinner (`scripts/python/thin_patterns.py`):**
- AI-driven pattern density control
- Thins drum patterns to match original's onset density
- Prevents tempo detection errors from too many drum hits
- Parses and modifies Strudel bar arrays

**Editability / Replay Detector (`scripts/python/editability_check.py`, spec 003 Slice 1):**
- Static analysis of a `.strudel` file against `values.md`: R1 `slice(N,run(N)).slow(N)`/`loopAt`
  reconstruction, R2 full-stem or per-bar-loop sounds (`originalfull`, `vocalsfull`, `drumsloop`…),
  R3 ≥1 editable voice, R4 texture allowance (`// texture` marker + ≥2 editable voices), R5 loop-only,
  R6 `generation_mode` header/inference. Exit 0 pass / 1 fail / 2 parse error; `--json` for tooling.
- Current state: v012 and v023 FAIL (v023 only on the `vocalsfull` line); v023 minus that voice PASSES as
  `sample-instrument`. Slice 2 wires it ahead of compare/gate so replay is never scored.

**Audio Comparison (`scripts/python/compare_audio.py`):**
- Compares rendered output vs original stems
- **CRITICAL: Uses MAE for frequency balance, NOT cosine similarity!**
  - Cosine was hiding 20%+ band differences (showed 95% when sub_bass was -25% off!)
  - MAE properly penalizes per-band differences
  - Penalty if ANY band is >15% off
- **Similarity = 0.5 × static + 0.5 × temporal (Oct 2026):**
  - `static_similarity` (time-averaged — "sounds like this mix"): Frequency Balance **40%**, MFCC 20%,
    Energy 15%, Brightness 15%, Tempo 5%, Chroma 5%
  - `temporal_similarity` (time-aligned — "is this song, in time"): render aligned to the original by
    onset-envelope cross-correlation within one bar, then the mean (clamped 0–1) of frame-wise chroma
    correlation, frame-wise log-mel correlation, onset F1 (±50 ms), RMS-envelope correlation →
    `comparison.temporal`
  - Section windows use the same 50/50 split (per-window `static`/`temporal` fields)
  - `--control <other same-genre original.wav>` → `comparison.chance` + `margin_over_chance`; the gate
    fails below `min_margin_over_chance` (0.02). `editable-pipeline.sh` stage 8 picks the control via
    `pipeline_helpers.py control`. Genre-wide floors (old scale) are checked against `static_similarity`.
- Reference-side features (the original's whole-file features, onset envelope, chroma) and the `--control` score are cached per track in `.cache/compare-features/` (`compare_cache.py`, keyed on content SHA-256 + analysis params + a code version; results field-for-field identical; `MIDIGREP_COMPARE_CACHE=0` bypasses) - a warm compare is ~4-5 s instead of 10-13 s
- Tracks per-band differences in `band_differences` and `worst_band_diff`
- Generates 6 individual chart images + combined comparison chart
- Saves comparison.json for HTML report data
- Accepts `--config` for AI-derived tempo tolerance from synth_config.json

**Mel Spectrogram Analyzer (`scripts/python/spectrogram_analyzer.py`):**
- Deep mel spectrogram analysis for AI learning
- Compares original vs rendered spectrograms to identify:
  - Which frequency bands differ at which times
  - Envelope/amplitude differences over time
  - Harmonic content differences
  - Transient/attack differences
- Generates actionable insights for LLM prompts (dB differences → gain multipliers)

**Sound Selector (`scripts/python/sound_selector.py`):**
- Complete Strudel sound catalog:
  - **67 drum machines** from tidal-drum-machines (Roland, Linn, Akai, Boss, Korg, etc.)
  - **128 General MIDI instruments** (gm_* prefix)
  - 5 basic waveforms + ZZFX synths
- **17 genre palettes** (brazilian_funk, electro_swing, house, jpop, trance, lofi, synthwave, etc.)
- Sound alternation patterns using `<sound1 sound2>` syntax
- Timbre-based selection (brightness, warmth, attack time, harmonic richness)
- **Genre-Aware Sound RAG** (`retrieve_genre_context(genre)`):
  - Returns ~40-token compact string of genre-appropriate sounds for LLM prompts
  - Replaces sending the full 800-token catalog to the LLM (760 tokens saved per call)
  - Falls back to "default" palette for unknown genres
  - Injected into `ollama_codegen.py` `build_prompt()` and `ollama_agent.py` `generate()`/`add_iteration_result()`
  - Example: `Available sounds for brazilian_funk (aggressive, punchy, 808-heavy) — Bass: sawtooth, gm_synth_bass_1 | Lead: gm_lead_2_sawtooth, supersaw | ...`

**HTML Report (`scripts/python/generate_report.py`):**
- Self-contained single-file HTML report with embedded audio and charts
- **DAW-Style Audio Studio Player** with ISOLATED stem groups:
  - **Original Stems Section**: melodic, drums, bass, vocals
    - Play/Stop button for entire section
    - Individual mute (M) buttons per stem
    - Waveform visualizations
  - **Rendered Stems Section**: render-melodic, render-drums, render-bass
    - Completely isolated from Original (NEVER play together)
    - Same controls: Play/Stop + per-stem mute
  - **Iteration History Section**: per-iteration stem tracks (melodic, drums, bass)
    - Sub-headers with version number and similarity score (color-coded)
    - Mute buttons per iteration stem for isolated A/B comparison
    - Falls back to single full-mix track when stems unavailable
    - Playback group isolation: each iteration plays independently
  - Web Audio API for synchronized playback
  - Volume faders per stem
  - Synchronized playback controls
  - A/B comparison mode (toggle between original and rendered)
  - **Shimmer skeleton loading**: animated placeholder while audio decodes, removed on waveform draw
- **Per-stem comparison charts** (bass, drums, melodic)
- Visual comparison charts (spectrograms, chromagrams, frequency bands, similarity)
- HTML-based data tables (copyable text, not images)
- Strudel code block with copy button
- Dark theme styled like Playwright/Jupyter reports

**Go Report Generator (`internal/report/generator.go`):**
- Type-safe Go implementation that can replace Python report generator
- Embeds audio files as base64 for self-contained HTML
- Parses comparison.json and ai_params.json for data tables
- Same feature set as Python version with better type safety

## Tech Stack

- **Language**: Go 1.25+
- **CLI Framework**: Cobra
- **Web Framework**: Chi + HTMX + Go templates
- **Audio Processing**: Python scripts (demucs, basic-pitch, librosa)
- **Audio Rendering**: TypeScript/Node.js — Puppeteer + headless Chromium running `@strudel/web` 1.3.0 (`render-strudel-offline.ts`)
- **YouTube Download**: yt-dlp

## Project Structure

```
midi-grep/
├── cmd/midi-grep/main.go       # CLI entrypoint (extract, serve commands)
├── internal/
│   ├── audio/
│   │   ├── input.go            # File validation, format detection
│   │   ├── stems.go            # Demucs stem separation wrapper
│   │   └── youtube.go          # yt-dlp integration
│   ├── analysis/analysis.go    # BPM & key detection via librosa
│   ├── midi/
│   │   ├── transcribe.go       # Basic Pitch wrapper
│   │   └── cleanup.go          # Quantization, velocity filtering
│   ├── pipeline/orchestrator.go # End-to-end CLI pipeline (calls Python AI for code gen)
│   ├── server/
│   │   ├── server.go           # HTTP server setup
│   │   ├── handlers.go         # Request handlers
│   │   ├── jobs.go             # Background job processing
│   │   └── templates/          # HTMX templates
│   ├── exec/runner.go          # Python subprocess execution
│   ├── progress/progress.go    # CLI progress output
│   ├── workspace/workspace.go  # Temp file management
│   ├── errors/errors.go        # Custom error types
│   ├── cache/cache.go          # Stem + output caching with versioning
│   ├── drums/detector.go       # Drum pattern detection
│   └── report/generator.go     # Go HTML report generation (replaces Python)
├── scripts/
│   ├── midi-grep.sh            # Main CLI wrapper script
│   ├── extract-youtube.sh      # Quick YouTube extraction
│   ├── node/                   # TypeScript audio rendering
│   │   ├── src/
│   │   │   ├── render-strudel-offline.ts    # DEFAULT renderer: Strudel renderPatternAudio, OfflineAudioContext
│   │   │   └── record-strudel-blackhole.ts  # Puppeteer + BlackHole recorder (cross-check; pitch-shift defect)
│   │   ├── dist/               # Compiled JavaScript output
│   │   ├── package.json        # Node.js dependencies
│   │   └── tsconfig.json       # TypeScript configuration
│   └── python/
│       ├── separate.py         # Demucs stem separation (melodic/bass/drums/vocals)
│       ├── analyze.py          # BPM/key detection with candidates
│       ├── detect_drums.py     # Drum onset detection and classification
│       ├── smart_analyze.py    # Advanced chord/section detection
│       ├── chord_to_strudel.py # Chord-based Strudel generation
│       ├── transcribe.py       # Basic Pitch transcription
│       ├── cleanup.py          # MIDI quantization
│       ├── detect_genre_dl.py  # CLAP-based deep learning genre detection
│       ├── audio_to_strudel_params.py # AI-driven effect parameter suggestion
│       ├── compare_audio.py    # Rendered vs original audio comparison
│       ├── generate_report.py  # HTML report generation
│       ├── ollama_codegen.py   # Ollama LLM code gen with genre sound RAG
│       ├── spectrogram_analyzer.py # Mel spectrogram deep analysis for AI
│       ├── sound_selector.py   # Complete sound catalog (67 drums, 128 GM)
│       ├── synth_profiles.py   # Per-genre synthesis profiles + sidechain depth/instruction
│       ├── thin_patterns.py    # Pattern density control
│       ├── learn_artist.py     # Artist-specific learning
│       ├── seed_knowledge.py   # Knowledge base seeding
│       ├── requirements.txt
│       └── rave/               # RAVE generative model system
│           ├── __init__.py
│           ├── cli.py          # CLI wrapper for pipeline
│           ├── pipeline.py     # End-to-end generative pipeline
│           ├── trainer.py      # RAVE + Granular model training
│           ├── repository.py   # Model storage + GitHub sync
│           └── timbre_embeddings.py # OpenL3/CLAP timbre analysis
├── internal/
│   ├── generative/pipeline.go  # Go wrapper for RAVE pipeline
│   └── cache/cache.go          # Stem caching (by URL/file hash)
├── context/                    # AWOS product documentation
│   ├── product/
│   │   ├── product-definition.md
│   │   ├── values.md           # editability contract (replay forbidden)
│   │   ├── roadmap.md          # hand-maintained (AWOS retired /awos:roadmap)
│   │   ├── architecture.md
│   │   ├── delivery-flow.md    # decisions behind /implement-feature and /fix-bug
│   │   └── hired-agents.md     # specialist roster + hooks + gaps
│   └── spec/
│       ├── 001-core-pipeline/
│       ├── 002-ml-customization/
│       └── 003-editable-strudel-generation/   # functional + technical + tasks
├── eval/                       # similarity gate: gate.py, thresholds.yaml, datasets/
├── mcp_servers/loop/           # FastMCP: render_strudel, compare_render, verify_strudel, eval_gate
├── .sisyphus/                  # plan + evidence trail for multi-iteration runs
├── Makefile
├── docker-compose.clickhouse.yml   # optional ClickHouse store (app Dockerfile retired Oct 2026)
└── go.mod
```

## Key Patterns

### Go/Python Subprocess Integration

Go orchestrates Python scripts via `internal/exec/runner.go`:

```go
runner := exec.NewRunner("", scriptsDir)
result, err := runner.RunScript(ctx, "separate.py", inputPath, outputDir)
```

The runner auto-detects the Python venv at `scripts/python/.venv`.

### Error Handling

Custom errors in `internal/errors/errors.go`:
- `ErrFileNotFound`, `ErrUnsupportedFormat`, `ErrTimeout`
- `ProcessError` for Python subprocess failures

### Workspace Management

Each job gets an isolated temp directory via `internal/workspace/workspace.go`:
```go
ws, _ := workspace.Create()
defer ws.Cleanup()
// ws.PianoStem(), ws.RawMIDI(), etc.
```

### Web Interface

- HTMX for reactivity (no JavaScript frameworks)
- SSE for real-time progress updates
- Go templates with PicoCSS styling
- Job runner (`internal/server/jobs.go`) generates through `internal/codegen` with the CLI's generator
  (`ollama_codegen.py`); a failed generation fails the job (no placeholder piece)

## Common Tasks

### Adding a new processing stage

1. Create Python script in `scripts/python/`
2. Add Go wrapper in `internal/<domain>/`
3. Update pipeline in `internal/pipeline/orchestrator.go`
4. Update progress stages in `internal/progress/progress.go`

### Code Generation: two paths

**Go does NOT generate Strudel code.** All Strudel code is generated in Python, on one of two paths:

1. **Editable pipeline** (`scripts/editable-pipeline.sh`, the product path): `scripts/python/generate_dynamic_strudel.py`
   writes the editable bar-array pieces (`--mode sample-instrument|synth`) from the transcribed notes and drum onsets;
   `scripts/auto-calibrate.sh` tunes its knobs from measured comparisons. No LLM is involved.
2. **`midi-grep extract`** (LLM-first, the original path): Go (`internal/pipeline/orchestrator.go`) does stems, BPM/key
   and genre, then calls `codegen_orchestrator.py` (`--codegen orchestrated`, the CLI default) or `ollama_codegen.py`
   (`--codegen single`); `--iterate` runs `ai_improver.py`.

Both verify on the offline Strudel renderer (`scripts/node/src/render-strudel-offline.ts`; BlackHole recorder = cross-check).

**Why LLM-first (for `extract`)?**
- Hardcoded Go patterns don't generalize across genres
- LLM can adapt to any audio characteristics
- ClickHouse stores learning for incremental improvement

**`scripts/python/ollama_codegen.py`** - Ollama-powered Strudel code generator:
- Replaced the rule-based `ai_code_generator.py` (deleted); the legacy `--codegen single` path
- `build_prompt()` includes genre-aware sound RAG context (~40 tokens vs 800)
- Example sounds in the prompt use genre-appropriate palette (not hardcoded)
- Enforces 3-voice structure (bass, lead, drums) via `enforce_three_voices()`
- Comprehensive `fix_strudel_syntax()` auto-corrects LLM hallucinations

**Go Pipeline Role** (no code generation):
- Stem separation via Demucs
- BPM/key detection via librosa
- Genre auto-detection (Brazilian funk, phonk, synthwave, etc.)
- Style detection (passed as hints to the Python codegen)
- Calls the Python codegen for all Strudel code
- Manages caching and output versioning

### Detection Candidates

All detection algorithms show top candidates in the output header for transparency:

```javascript
// Key candidates: C# minor (80%), G# minor (67%), E major (61%), B major (58%), C# major (47%)
// BPM candidates: 136 (100%), 68 (70%)
// Time sig candidates: 4/4 (100%), 2/4 (100%), 6/8 (51%)
// Style candidates: trance (105%), electronic (95%), house (90%)
```

This helps users understand the analysis confidence and pick alternatives if needed.

### Output Format

The default output uses **bar arrays with effect functions**:

```javascript
// Bar arrays - one string per bar
let bass = ["c2 ~ e2 ~", "f2 ~ g2 ~", ...]
let mid = ["c4 e4 g4", "d4 f4 a4", ...]
let high = ["c5 ~ e5", "g5 ~ b5", ...]
let drums = ["bd ~ sd ~", "bd sd ~ hh", ...]

// Effect functions (applied at playback)
let bassFx = p => p.sound("supersaw").lpf(800).room(0.1)
let midFx = p => p.sound("gm_pad_poly").lpf(4000).room(0.2)
let highFx = p => p.sound("gm_lead_5_charang").delay(0.15)
let drumsFx = p => p.bank("RolandTR808").room(0.15)

// Play all
$: stack(
  bassFx(cat(...bass.map(b => note(b)))),
  midFx(cat(...mid.map(b => note(b)))),
  highFx(cat(...high.map(b => note(b)))),
  drumsFx(cat(...drums.map(b => s(b))))
)

// Mix & match bars:
// $: bassFx(note(bass[0]))
// $: cat(...bass.slice(0,4).map(b => note(b)))
```

This format allows users to:
- Pick individual bars: `bass[3]`
- Slice ranges: `bass.slice(0,4)`
- Mix voices freely in the stack
- Modify effects without touching patterns

### Style-specific effects

Each style has unique effect settings:
- **piano**: Minimal effects, natural envelope, clip=1.0
- **synth**: Phaser, vibrato, saw LFO, ADSR, FM synthesis, echo, superimpose, off, tremolo, filter envelope, jux (high voice)
- **orchestral**: Long attack envelope, vibrato, more reverb, clip=1.5 (sustained), tremolo, superimpose, off, sometimes
- **electronic**: Phaser, distort, saw LFO, ADSR, FM synthesis, echo, superimpose, off, tremolo, filter envelope, sidechain ducking, iter, ply (bass), clip=0.8 (punchy)
- **jazz**: Perlin LFO (organic), vibrato, swing, off (harmonic), sometimes/rarely
- **lofi**: Bitcrush, coarse, perlin LFO, degradeBy, swing, echo, superimpose, iter, sometimes/rarely, clip=1.1

### Adding CLI flags

Edit `cmd/midi-grep/main.go`:
- Add flag in `init()`
- Use in `runExtract()` or `runServe()`

## Build & Run

```bash
# Build
go build -o bin/midi-grep ./cmd/midi-grep

# Standard mode (note transcription - best for piano)
./bin/midi-grep extract --url "https://youtu.be/..."

# Chord mode (best for electronic/funk/EDM - detects chord progression)
./bin/midi-grep extract --url "https://youtu.be/..." --chords

# Force fresh extraction (skip cache)
./bin/midi-grep extract --url "https://youtu.be/..." --no-cache

# Drums only
./bin/midi-grep extract --url "https://youtu.be/..." --drums-only

# Custom style
./bin/midi-grep extract --url "https://youtu.be/..." --style house

# Web server
./bin/midi-grep serve --port 8080
```

`scripts/editable-pipeline.sh` hosts the pack on R2 by default; `MIDIGREP_HOSTING=local` makes `--local` the default (a machine
without the Cloudflare token, e.g. autopilot on the second Mac); an explicit `--r2` / `--local` wins.

### CLI Flags (`midi-grep extract`)

The editable pipeline calls `extract` only for stage 1 (`--render none --iterate 0 --deep-genre=false --codegen none`: stems + analysis, no CLAP, no LLM); its own flags are in
`scripts/editable-pipeline.sh --help`.

| Flag | Description |
|------|-------------|
| `--chords` | Use chord-based generation (better for electronic/non-piano) |
| `--no-cache` | Skip stem cache, force fresh extraction |
| `--drums` | Include drum patterns (default: on) |
| `--drums-only` | Extract only drums |
| `--style` | Sound style (auto, piano, synth, electronic, house, etc.) |
| `--quantize` | Quantization (4, 8, 16) |
| `--simplify` | Simplify notes (default: on) |
| `--drum-kit` | Drum kit (tr808, tr909, linn, acoustic, lofi) |
| `--codegen` | `orchestrated` (default), `single`, or `none` (no LLM: stems + analysis + metadata only) |
| `--render` | Render audio to WAV (default: `auto`, use `none` to disable). **Always outputs stems** |
| `--brazilian-funk` | Force Brazilian funk mode (auto-detected normally) |
| `--genre` | Manual genre override (`brazilian_funk`, `brazilian_phonk`, `retro_wave`, `synthwave`, `trance`, `house`, `lofi`, `jazz`) |
| `--deep-genre` | Run `detect_genre_dl.py` (CLAP) from the extract path (default: enabled, skipped when `--genre` is specified); a certain verdict replaces the BPM/note heuristics, an uncertain or failed one falls back to them with a warning |
| `--iterate N` | AI-driven improvement iterations (default: 20) |
| `--target-similarity` | Target similarity for --iterate (0.0-1.0, default: 0.99 = always run all iterations) |
| `--ignore-gate-stop` | Keep iterating toward `--target-similarity` even after the eval-gate floor is cleared (disables the early-success stop; auto-reject + reporting stay on) |

### Default Analysis Features of `midi-grep extract` (Always Enabled)

These apply to the `extract` path (not to `scripts/editable-pipeline.sh`, whose stage 10 builds the report,
with render stems from the renderer itself, `solo_stems.py`). On `extract`, the following are **enabled by default**:

1. **Stem Rendering**: Renders 3 separate stems (`render_bass.wav`, `render_drums.wav`, `render_melodic.wav`)
2. **Per-Stem Comparison**: Generates per-stem comparison charts (`chart_stem_bass.png`, `chart_stem_drums.png`, `chart_stem_melodic.png`)
3. **Overall Comparison**: Generates combined comparison chart and `comparison.json`
4. **AI-Driven Improvement**: 20 iterations by default with 99% target (ensures ALL iterations run)
5. **Iteration Stem Separation**: Batch Demucs on each iteration render → per-iteration melodic/drums/bass stems
6. **HTML Report**: Self-contained DAW-style player with isolated Original/Rendered/Iteration stem groups and shimmer loading

### AI-Driven Iterative Improvement

The `--iterate` flag (on `midi-grep extract`) enables LLM-driven code improvement (`ai_improver.py`; Ollama by default, Claude API with `--ollama=false`). Renders go through `renderer.py`, i.e. the offline renderer by default:

```bash
# Run 5 iterations, target 70% similarity
./bin/midi-grep extract --url "..." --iterate 5

# Higher target similarity
./bin/midi-grep extract --url "..." --iterate 10 --target-similarity 0.80
```

**How it works:**
1. Extract and render initial Strudel code
2. Compare rendered audio with original (frequency bands, MFCC, chroma)
3. Send comparison results to LLM (Ollama local or Claude API)
4. LLM analyzes gaps and generates improved code
5. **Eval gate** (`eval/thresholds.yaml`): each render is scored against an absolute, genre-aware
   similarity floor. Once any iteration clears the floor, later below-floor renders are
   auto-rejected (reverted to best), and the loop **early-success stops** as soon as the floor is
   cleared (no further iterations spent climbing toward the higher `--target-similarity`; pass
   `--ignore-gate-stop` to keep climbing). The
   final result is reported PASSED/FAILED vs the floor and recorded in `iterations.json` (`gate`
   block) + the `improve_strudel` return dict. The gate is resilient — a missing `eval/`/pyyaml
   disables it without breaking the run.
6. Repeat until target similarity or max iterations reached
7. Batch stem separation: run Demucs on each iteration render to produce per-iteration stems
8. Store all runs in ClickHouse for incremental learning
9. Generate HTML report with per-iteration stem tracks (mute buttons, shimmer loading)

**LLM Options:**

| Flag | Description |
|------|-------------|
| `--ollama` | Use Ollama (local, free) - **default: enabled** |
| `--ollama-model` | Model to use (default: `midi-grep-strudel-mistral`) |

```bash
# Default: uses Ollama (free, local) with midi-grep-strudel-mistral
./bin/midi-grep extract --url "..." --iterate 5

# Use Claude API instead (requires ANTHROPIC_API_KEY)
./bin/midi-grep extract --url "..." --iterate 5 --ollama=false

# Use a specific Ollama model (e.g. fast smoke runs)
./bin/midi-grep extract --url "..." --iterate 5 --ollama-model llama3.1:8b
```

**Ollama Setup (one-time):**
```bash
# Install
brew install ollama

# Start service
ollama serve  # or: brew services start ollama

# Build the default custom model (constrains hallucinations via Modelfile system prompt)
ollama pull mistral-small
ollama create midi-grep-strudel-mistral -f Modelfile.mistral
```

**Tested Models (default chosen for 24GB RAM):**
| Model | Size | Speed | Quality | Notes |
|-------|------|-------|---------|-------|
| `midi-grep-strudel-mistral` | ~13GB | Medium | ⭐⭐⭐⭐ | **Default** — `mistral-small` base + Modelfile system prompt; middle ground, fits 24GB alongside Demucs/BlackHole |
| `midi-grep-strudel` | 42GB | Slow | ⭐⭐⭐⭐⭐ | `llama3.3:70b` base; best quality but needs ~48GB RAM (unusable on 24GB) |
| `llama3.1:8b` | 4.9GB | Fast | ⭐⭐ | Fast smoke runs only — hallucinates sound names, weak `arrange()` structure |

**Why a custom model?** The `Modelfile`/`Modelfile.mistral` SYSTEM prompt enforces the 3-voice `arrange()` structure and the sound-naming rules that stop the LLM inventing sounds like `sub_bass`. Applying it to a `mistral-small` base gives the best quality that fits 24GB RAM. The plain `llama3.1:8b` (no system prompt) hallucinates and produces sparse, low-energy arrangements.

**Strudel Code Validation & Genre RAG (`scripts/python/ollama_agent.py`):**

The agent uses **Genre-Aware Sound RAG** to provide only ~15 genre-relevant sounds per Ollama call, reducing hallucinated sound names. It also validates generated code and rejects invalid methods:

```python
INVALID_METHODS = [
    '.peak(',      # Doesn't exist - use .hpf() instead
    '.volume(',    # Should be .gain()
    '.eq(',        # Use .lpf/.hpf instead
    '.filter(',    # Too generic
    '.bass()', '.treble()', '.mid()', '.high()', '.low()',  # Not methods
]
```

- `_validate_code()` rejects code with invalid methods
- `last_validation_error` tracks rejection reason
- `ai_improver.py` skips iteration on validation failure (continues instead of crash)
- System prompt tells LLM what methods NOT to use

**ClickHouse for Learning Storage (`scripts/python/ai_improver.py`):**

ClickHouse stores all improvement runs for incremental learning across tracks.

**Tables:**
- `midi_grep.runs` - Every render attempt with similarity scores
  - `track_hash` - Unique identifier for the track
  - `version` - Run version number
  - `similarity_overall`, `similarity_mfcc`, `similarity_chroma`, etc.
  - `strudel_code` - The generated code for this run
  - `parameters` - JSON of effect parameters used
  - `genre`, `bpm`, `key_type` - Track metadata for context matching

- `midi_grep.knowledge` - Learned parameter improvements
  - `parameter_name` - Which parameter was changed (e.g., "bassFx.gain")
  - `parameter_old_value`, `parameter_new_value` - Before/after values
  - `similarity_improvement` - How much similarity increased
  - `confidence` - Statistical confidence in this learning
  - `genre`, `bpm_range_low`, `bpm_range_high`, `key_type` - Context for applying

**How learning works:**
1. Each render run is stored with full metadata
2. When parameters improve similarity, the delta is stored in `knowledge`
3. Future tracks query `knowledge` for similar context (genre, BPM, key)
4. System applies proven improvements automatically

**Setup:**
```bash
# Option 1: Local (development) - auto-used, no setup needed
./bin/clickhouse local --path .clickhouse/db --query "SELECT 1"

# Option 2: Docker (production)
docker-compose -f docker-compose.clickhouse.yml up -d

# Query stored runs
./bin/clickhouse local --path .clickhouse/db --query "SELECT track_hash, version, similarity_overall FROM midi_grep.runs ORDER BY created_at DESC LIMIT 10"
```

### Generative Mode Commands

The `generative` command (aliases: `gen`, `rave`) provides neural synthesizer training:

```bash
# List available generative models
./bin/midi-grep generative list

# Train a new granular model (fast, uses onset detection)
./bin/midi-grep generative train piano.wav --name my_piano --mode granular

# Train a RAVE neural network (quality, takes hours)
./bin/midi-grep generative train piano.wav --name my_synth --mode rave --epochs 500

# Search for similar models before training
./bin/midi-grep generative search piano.wav --threshold 0.85

# Process stems through full pipeline (auto-trains or reuses models)
./bin/midi-grep generative process ./stems --track-id mytrack

# Start local HTTP server for Strudel samples
./bin/midi-grep generative serve --port 5555

# After starting server, use in Strudel:
# await samples('http://localhost:5555/my_piano/')
# $: note("c3 e3 g3").sound("my_piano")
```

| Flag | Description |
|------|-------------|
| `--mode` | Training mode: `granular` (fast) or `rave` (quality) |
| `--models` | Models repository directory (default: `models`) |
| `--github` | GitHub repo for sync (e.g., `user/midi-grep-sounds`) |
| `--threshold` | Similarity threshold for reusing models (0.0-1.0, default: 0.88) |
| `--epochs` | Training epochs for RAVE mode (default: 500) |
| `--midi` | Transcribed stem (.mid): cut one note-aligned grain per note (granular mode) — what the pipeline uses |
| `--grain-ms` | Fixed grain duration in ms (granular mode); only passed when set — otherwise the length is derived from the music (note boundaries with `--midi`, else the stem's inter-onset intervals) |

## Genre Auto-Detection

The pipeline includes intelligent genre detection in `internal/pipeline/orchestrator.go`:

**Detection Functions:**
- `shouldUseBrazilianFunkMode()` - Detects Brazilian funk (BPM 130-145 or half-time 85-95, rejects long synth notes)
- `shouldUseBrazilianPhonkMode()` - Detects Brazilian phonk (BPM 80-100 or 145-180, darker sound)
- `shouldUseRetroWaveMode()` - Detects synthwave/retro wave (longer note durations, BPM 130-170)

**Manual Override:**
The `--genre` flag bypasses auto-detection and forces a specific genre:
```go
switch cfg.GenreOverride {
case "brazilian_funk":
    cfg.BrazilianFunk = true
case "retro_wave", "synthwave":
    cfg.SoundStyle = "synthwave"
    skipAutoDetection = true
// ...
}
```

**The genre that drives the pipeline is resolved in stage 1b** (`pipeline_helpers.py stamp`; the Go heuristics above only
feed the Go run). Precedence, recorded as `genre_basis` in the track's `metadata.json`:
1. `--genre` override (`override`);
2. the owner's label registry `eval/datasets/genre_labels.yaml` (`cache_key -> genre`; `label`, certain). It is separate from
   `reference_tracks.yaml`, the gate dataset;
2b. the AUTOMATIC registry beside it, `eval/datasets/genre_labels_auto.yaml` (`auto-label`; owner request 2026-11-07: the
   owner gives no hints). Stage 1b runs `scripts/python/genre_text.py`: the local Ollama model (`mistral-small`, temperature 0)
   reads the track's published YouTube metadata (title, channel, tags, description) and answers one detector genre key or
   `unknown`, quoting evidence that must occur verbatim in the metadata, at least one quote NAMING the genre (a word
   of its key or palette alias that no other genre shares, `genre_text.names_genre`: "funk carioca" yes; an artist name
   like "Mc Erikah" no - that is the model's prior about the artist, not the metadata). When that verdict equals the audio verdict (the kNN
   genre, or CLAP's when it cleared its margin rule and the kNN supports nothing - how a new genre gets its first members)
   the stamp writes an automatic label; it then counts like an owner label (kNN member, the >= 2 tracks a floor needs).
   Neither source labels alone; the owner's label wins. Each automatic row carries the rule version
   (`genre_text.PROMPT_VERSION`); a row from another version is void and the track is re-decided on its next run;
3. kNN of the track's CLAP audio embedding against the labelled tracks (`scripts/python/genre_knn.py`; `knn`). A genre G
   supports the track iff G has >= 2 labelled members and the track's mean cosine to them is >= the lowest leave-one-out
   score among them (conformal-style, level 1/(k+1); no tuned constant). Embeddings are cached under
   `.cache/genre-embeddings/<model-space>/`; `genre_knn.py ensure` fills them, `genre_knn.py loo` evaluates;
4. CLAP zero-shot (`detect_genre_dl.py`: window-mean cosine to prompt ensembles over the whole track + margin rule). If the
   kNN could run and no genre supports the track, CLAP's answer is kept only as the sound-palette guess and marked
   `genre_uncertain`, `genre_ref: unreferenced` (gate default floor, no calibration neighbours, no floor recorded).

`genre` = best guess (palette, generator header); `genre_ref` = the genre the reference tables are consulted for.
A labelled genre without measured floors (`retro_wave`) gets the genre-wide/default floor flagged `reference_floor: false`
("no measured floor for retro_wave"), no funk borrowing; `record-floor` writes a genre's mode floor only once >= 2 labelled tracks of it exist, owner or automatic (spec 004 §2.3 amended 2026-10-29 / 2026-11-07), and palette `synthwave` (`sound_selector.GENRE_ALIASES`).
Honest limit (leave-one-out over the 5 labelled tracks): CLAP embeddings separate funk from "electro with vocals" only
weakly, so a funk track can come back `unknown` from the audio alone; the published-metadata verdict is the second source that
labels it automatically (never lower the kNN rule).
A label added after a track's first run reaches it on the next run: stage 1b re-stamps the genre when
`pipeline_helpers.py label-stale` says a registry disagrees with the stamp (or an unlabelled track has no metadata verdict yet) (`stamp --keep-tempo`, so the refined bpm/key
and everything built at them stay), and when that changes `genre_ref` the calibration workdirs' `best.code` is dropped so
stage 7 recalibrates under the new floors and neighbours.

## Dependencies

### Go
- `github.com/spf13/cobra` - CLI framework
- `github.com/go-chi/chi/v5` - HTTP router

### Python (in venv)
- `demucs` - Stem separation
- `basic-pitch` - Audio-to-MIDI
- `librosa` - Audio analysis
- `pretty_midi` - MIDI manipulation
- `openl3` - Timbre embeddings for RAVE pipeline
- `laion-clap` - Deep learning genre detection + timbre embeddings
- `acids-rave` - (Optional) Full RAVE neural network training

### Node.js/TypeScript (in scripts/node)
- `puppeteer` + `@strudel/web` 1.3.0 + `@strudel/soundfonts` 1.2.6 - the offline renderer (real Strudel in headless Chromium)
- `node-web-audio-api` - still a dependency in `package.json`; the deleted Node synthesis renderer used it
- `typescript` - TypeScript compiler
- `@types/node` - Node.js type definitions

### System
- `yt-dlp` - YouTube downloads
- `ffmpeg` - Audio format conversion

## Testing

```bash
# Run Go tests
go test ./...

# Python tests
cd scripts/python && .venv/bin/python -m pytest -q tests test_*.py

# Node renderer tests
cd scripts/node && npm test
```

## Domain Experts

When working on specific areas, the golang-expert (`.claude/agents/golang-expert.md`) provides patterns for:
- Concurrency (errgroup, channels)
- Error handling (wrapping, sentinel errors)
- Interface design
- Subprocess execution

## Notes

- **Python 3.11 is the target** (venv is 3.11.x). The ML stack pins us here: `basic-pitch` needs
  TensorFlow 2.15 + `keras<3`, which do not support 3.12+. **Do NOT use 3.12-only syntax** — most
  notably the `type X = ...` alias statement (use plain `X = ...` aliases). `StrEnum`,
  `dataclass(slots=True)`, `Protocol`, and `X | None` are all fine on 3.11.
- First run downloads ~1GB of ML models
- Stem separation is CPU-intensive (1-2 min per track)
- HTMX used for web UI - no client-side JS frameworks
