# Product Roadmap: MIDI-grep

_This roadmap outlines our strategic direction based on customer needs and business goals. It focuses on the "what" and "why," not the technical "how."_

> **Status (2026-11-13):** the current work is **Phase 11** (editable pipeline, honest scoring, generalization).
> Merged through PR #42; no open PRs.
> Phases 1–10 describe the original `midi-grep extract` path (LLM codegen, `--iterate`); their similarity numbers are
> on the pre-2026-10-18 time-averaged scale, many measured on BlackHole renders that were later found pitch-shifted.

---

## Phase 1: Core Pipeline (Foundation) ✅ COMPLETE

_The highest priority features that form the core audio-to-code pipeline._

- [x] **Audio Processing Core**
  - [x] **Audio Input Handler:** Accept WAV and MP3 files via CLI arguments
  - [x] **YouTube Support:** Accept YouTube URLs and automatically download audio via yt-dlp
  - [x] **Stem Separation Engine:** Isolate piano/instrumental tracks using Demucs
  - [x] **Audio-to-MIDI Transcription:** Convert isolated stem to MIDI using Basic Pitch

- [x] **Analysis & Detection**
  - [x] **BPM Detection:** Analyze audio tempo with confidence score
  - [x] **Key Detection:** Identify musical key/scale (e.g., A minor, C major)

- [x] **Output Generation**
  - [x] **MIDI Cleanup & Quantization:** Remove noise, filter short notes, snap to grid
  - [x] **Strudel Code Generator:** Transform MIDI into playable `note()` patterns
  - [x] **Voice Separation:** Split into bass/mid/high voices with `stack()`

- [x] **CLI & Web Interface**
  - [x] **Command-Line Tool:** `midi-grep extract` with flags for input, URL, quantization
  - [x] **Web Server:** Go + Chi + HTMX with real-time SSE progress
  - [x] **Bash Scripts:** Flexible wrapper scripts with interactive prompts

---

## Phase 2: Smart Sound Selection ✅ COMPLETE

_Intelligent instrument detection and appropriate Strudel sound mapping._

- [x] **Instrument-Aware Output**
  - [x] **Voice-Appropriate Sounds:** Map bass to `gm_acoustic_bass`/`gm_synth_bass_1`, mid to `gm_epiano1`, high to `gm_lead_2_sawtooth`
  - [x] **Sound Style Presets:** `--style piano|synth|orchestral|electronic|jazz|lofi`
  - [x] **GM Soundfont Integration:** Use full range of 128 General MIDI instruments
  - [ ] **Dynamic Sound Assignment:** Analyze timbre characteristics to choose appropriate sounds (future)

- [x] **User Sound Control**
  - [ ] **Custom Sound Mapping:** `--bass-sound gm_synth_bass_1 --mid-sound gm_epiano1` (future)
  - [x] **Sound Palette Presets:** Pre-configured sound combinations (piano, synth, orchestral, electronic, jazz, lofi)
  - [x] **Per-Voice Gain Control:** Balance volumes between bass/mid/high

- [x] **Stem Selection** ✅ PARTIAL
  - [ ] **Target Instrument Flag:** `--instrument piano|vocals|bass|drums|other`
  - [x] **Multi-Stem Output:** Extract piano + drums with `--drums` flag, drums-only with `--drums-only`
  - [x] **Separation Modes:** `separate.py --mode piano|drums|full` for different extraction modes
  - [ ] **Demucs Model Selection:** Use `htdemucs_6s` for 6-stem separation when needed

---

## Phase 3: Intelligent Extraction ✅ PARTIAL

_Moving from "dump all notes" to "find the actual riff."_

- [x] **Loop Detection** ✅
  - [x] **Pattern Recognition:** Automatically identify repeating 1-8 bar patterns
  - [x] **Loop Confidence Score:** Indicate how certain we are about detected loops (0.45 threshold)
  - [x] **Loop-Only Output:** Option to output just the core repeating pattern (`--loop-only` flag)

- [x] **Genre Auto-Detection** ✅ COMPLETE
  - [x] **Multi-Genre Detection:** Separate detection functions for Brazilian funk, Brazilian phonk, and retro wave/synthwave
  - [x] **Brazilian Funk Detection:** BPM 130-145 (or half-time 85-95), rejects long synth notes
  - [x] **Brazilian Phonk Detection:** BPM 80-100 or 145-180, darker sound profile
  - [x] **Retro Wave Detection:** Longer note durations, synthwave-style arpeggios
  - [x] **Template-Based Generation:** When funk detected, use authentic tamborzão drum patterns + 808 bass
  - [x] **Style Auto-Detection:** Analyze BPM, key (minor/major), note density to auto-select jazz/soul/funk/electronic/house/trance
  - [x] **Manual Genre Override:** `--genre` flag to force specific genre (`brazilian_funk`, `brazilian_phonk`, `retro_wave`, `synthwave`, `trance`, `house`, `lofi`, `jazz`)
  - [x] **Deep Learning Detection:** CLAP (Contrastive Language-Audio Pretraining) enabled by default for zero-shot genre classification (skipped when `--genre` is specified)

- [ ] **Motif Extraction**
  - [ ] **Melody vs Accompaniment:** Separate lead melodic line from harmonic backing
  - [ ] **Theme Identification:** Find recurring melodic themes throughout the track
  - [ ] **Hook Detection:** Identify the most memorable/distinctive musical phrase

- [ ] **Region Selection**
  - [ ] **Time Range:** `--start 0:30 --end 1:00` to extract specific section
  - [ ] **Bar Range:** `--bars 1-8` to extract specific measures
  - [ ] **Auto-Section Detection:** Identify intro/verse/chorus boundaries

- [x] **Smart Simplification** ✅
  - [x] **Note Density Control:** MaxNotesPerBeat=1 for clear patterns (configurable)
  - [x] **Chord Reduction:** MaxChordSize=2 to simplify complex voicings
  - [x] **Octave Consolidation:** Merge octave-doubled notes for cleaner output
  - [x] **Close Note Merging:** MergeThreshold=0.1 to merge notes within 100ms

---

## Phase 4: Enhanced Analysis ✅ MOSTLY COMPLETE

_Deeper musical understanding for better output._

- [x] **Advanced Rhythm Analysis** ✅
  - [x] **Time Signature Detection:** Identify 3/4, 6/8, 5/4, 2/4, 7/8 (accent-based detection)
  - [x] **Swing Detection:** Recognize swing feel (1.0=straight to 2.0=triplet), apply `.swing()`
  - [ ] **Groove Templates:** Apply detected groove to output patterns (future)

- [x] **Harmonic Analysis** ✅
  - [x] **Chord Recognition:** Detect chord types (major, minor, 7th, 9th, dim, aug, sus)
  - [x] **Chord Progression Detection:** Track chord changes over time with `arrange()`
  - [x] **Harmonic Rhythm:** Detect chord change points and durations
  - [x] **Key Detection from Chords:** Infer key from chord progression analysis

- [x] **Structural Analysis** ✅ COMPLETE
  - [x] **Section Detection:** Auto-detect intro, verse, chorus based on energy
  - [x] **Section Labels:** Time-stamped section markers in output header
  - [x] **Form Analysis:** Recognize AABA, ABA, AABB, verse-chorus, 12-bar blues structures

- [ ] **Confidence & Quality Metrics**
  - [ ] **Note Confidence Scores:** Per-note certainty from transcription
  - [ ] **Overall Quality Score:** Combined metric for transcription reliability
  - [ ] **Ambiguity Warnings:** Flag uncertain passages for manual review

- [x] **Drum Extraction** ✅ NEW
  - [x] **Drum Stem Separation:** Extract drum track using Demucs full mode
  - [x] **Drum Hit Detection:** Onset detection with librosa
  - [x] **Drum Classification:** Spectral analysis to identify bd/sd/hh/oh/cp
  - [x] **Drum Pattern Generation:** Generate `s()` patterns with `.bank()`
  - [x] **Drum Kit Selection:** TR-808, TR-909, LinnDrum, Acoustic, Lo-fi presets
  - [x] **Combined Output:** Merge melodic + drum patterns in `stack()`

---

## Phase 5: Rich Strudel Output ✅ COMPLETE

_Leveraging full Strudel capabilities for expressive output._

- [x] **Dynamic Expression**
  - [x] **Velocity Mapping:** Proper `.velocity()` patterns (0-1 range) per voice
  - [x] **Per-Voice Gain:** Base gain for voice level balance
  - [x] **Dynamic Range Expansion:** Style-specific velocity curve expansion
  - [x] **Accent Patterns:** Beat emphasis (downbeat, backbeat, offbeat) per style
  - [x] **Compressor:** `.compressor()` for dynamics control (electronic)

- [x] **ADSR Envelopes**
  - [x] **Per-Voice Envelopes:** Attack/decay/sustain/release per voice type
  - [x] **Style-Specific:** Longer attacks for orchestral, punchy for electronic
  - [x] **Voice-Appropriate:** Quick attack for bass, longer release for highs

- [ ] **Articulation & Duration** (future)
  - [ ] **Legato/Staccato:** Use `.legato()` for note lengths
  - [ ] **Sustain Pedal:** Detect and represent pedal markings
  - [ ] **Note Overlap:** Handle overlapping notes properly

- [x] **Effects & Processing**
  - [x] **Per-Voice Effects:** Voice-specific effect chains (filter, pan, reverb, delay, envelope)
  - [x] **Reverb Per-Voice:** Register-appropriate room size (less on bass, more on highs)
  - [x] **Filter Per-Voice:** HPF/LPF based on voice register
  - [x] **Delay on Highs:** Rhythmic delay on high voice for space
  - [x] **Stereo Panning:** Bass centered, mid/high with LFO stereo movement

- [x] **LFO & Modulation**
  - [x] **Multiple LFO Shapes:** sine, saw, tri, square, perlin (smooth random), rand
  - [x] **Style-Specific LFOs:** perlin for jazz/lofi (organic), saw for electronic (rhythmic)
  - [x] **Per-Voice LFO Speed:** Different speeds per voice for movement

- [x] **Style-Specific FX**
  - [x] **Synth:** Phaser, vibrato, FM synthesis
  - [x] **Electronic:** Phaser, distort, FM synthesis
  - [x] **Orchestral:** Vibrato with longer depth
  - [x] **Jazz:** Subtle vibrato
  - [x] **Lofi:** Bitcrush (crush), sample rate reduction (coarse)

- [x] **FM Synthesis**
  - [x] **FM Index:** `.fm()` for modulation brightness
  - [x] **FM Harmonicity:** `.fmh()` for timbre control
  - [x] **FM Envelope:** `.fmdecay()`, `.fmsustain()` for FM dynamics

- [x] **Tremolo & Filter Modulation**
  - [x] **Tremolo:** `.tremolo()`, `.tremolodepth()` for amplitude modulation
  - [x] **Tremolo Shape:** `.tremoloshape()` for waveform selection
  - [x] **Filter Envelope:** `.lpenv()`, `.lpattack()`, `.lpdecay()` for dynamic sweeps

- [x] **Sidechain/Ducking**
  - [x] **Duck Effect:** `.duck()` for sidechain-style pumping
  - [x] **Duck Parameters:** `.duckattack()`, `.duckdepth()` for timing/intensity

- [x] **Pattern Transforms**
  - [x] **Swing:** `.swing()` for jazz style shuffle feel
  - [x] **DegradeBy:** `.degradeBy()` for lofi random note removal
  - [x] **Iter:** `.iter()` for cyclic pattern variation (electronic/lofi)
  - [x] **Jux:** `.jux(rev)` for stereo width on synth style high voice
  - [x] **Ply:** `.ply()` for rhythmic density on electronic bass
  - [x] **Sometimes/Rarely:** `.sometimes()`, `.rarely()` for occasional effect variations (lofi)

- [x] **Articulation & Duration**
  - [x] **Clip/Legato:** `.clip()` for note duration (staccato/legato/sustained)
  - [x] **Style-Specific Legato:** Shorter for electronic, longer for orchestral

- [x] **Accumulation Effects**
  - [x] **Echo/Stutter:** `.echo(times, time, feedback)` for rhythmic repeats
  - [x] **Superimpose:** `.superimpose(add(0.03))` for detuned layering
  - [x] **Off:** `.off(time, add(interval))` for harmonic layering with offset
  - [x] **Scale:** `.scale("E:minor")` helper for key-aware quantization
  - [x] **Layer:** `.layer()` for parallel transformations (orchestral)
  - [x] **EchoWith:** `.echoWith()` for pitch-shifted echoes (electronic)

- [x] **Section Analysis**
  - [x] **Section Detection:** Auto-detect intro, verse, chorus based on energy
  - [x] **Section Comments:** Time-stamped section markers in output header
  - [x] **Energy Curve:** Calculate density + velocity + register energy per bar

- [ ] **Pattern Variations** (future)
  - [ ] **Multiple Takes:** Generate slight variations of the same pattern
  - [ ] **Humanization Options:** Add subtle timing/velocity variations
  - [ ] **Simplified Versions:** Output both full and simplified patterns

- [x] **Arrangement-Based Generation** ✅ NEW
  - [x] **Chord Variable:** `let chords = arrange([16, "<Cm7!4 Bb7>"], ...).chord()`
  - [x] **Voicings:** `.dict('ireal-ext').voicing()` for proper chord voicings
  - [x] **Chord-Derived Parts:** Pad, bass, arpeggio, melody all from same chord source
  - [x] **Root Notes Bass:** `chords.rootNotes(1)` for bass following chord roots
  - [x] **Arpeggiated Parts:** `n(run(8)).set(chords).voicing()` for arpeggios
  - [x] **Musical Variations:** `.sometimesBy()`, `.lastOf()`, `.mask()` patterns
  - [x] **Perlin Modulation:** `perlin.range()` for organic filter/parameter movement
  - [x] **Build Masks:** `.mask("<1!32 0!16>")` for arrangement drops/builds
  - [x] **CLI Flag:** `--arrange` to enable arrangement-based output

---

## Phase 6: Alternative Outputs

_Support for other live coding environments and formats._

- [ ] **Live Coding Formats**
  - [ ] **TidalCycles:** Haskell syntax output
  - [ ] **Sonic Pi:** Ruby syntax output
  - [ ] **SuperCollider:** SC patterns output
  - [x] **Hydra:** Visual pattern suggestions based on audio — done (spec 005 verified 2026-11-02, `scripts/python/visuals/`):
    a self-hosted model paints a realistic scene, Ollama writes the Hydra chain, controls read live from the piece's patterns

- [ ] **Standard Music Formats**
  - [ ] **ABC Notation:** For sheet music generation
  - [ ] **MusicXML:** Universal notation exchange
  - [ ] **LilyPond:** High-quality engraving format

- [ ] **Data Formats**
  - [ ] **JSON Export:** Raw note data for custom processing
  - [ ] **CSV Export:** Spreadsheet-compatible note list
  - [ ] **OSC Messages:** Real-time streaming to other apps

---

## Phase 7: User Experience ✅ PARTIAL

_Making the tool more interactive and user-friendly._

- [x] **Output Caching & Versioning** ✅ NEW
  - [x] **Versioned Outputs:** Each run creates v001, v002, etc. in `.cache/stems/{key}/`
  - [x] **Metadata Storage:** BPM, key, style, genre, notes, drum hits, timestamp saved in JSON
  - [x] **Latest Symlink:** `output_latest.strudel` always points to newest version
  - [x] **Iteration Support:** Compare previous outputs to track improvements

- [x] **Audio Rendering** ✅ COMPLETE
  - [x] **WAV Synthesis:** `--render` flag generates audio preview from patterns
  - [x] **Drum Synthesis:** Kick (808 pitch envelope), snare, hi-hat with proper envelopes
  - [x] **Bass Synthesis:** Sawtooth + sub-octave, low-pass filtered
  - [x] **Synth Voices:** Square/saw with ADSR envelopes, vocal chops, chord stabs, lead
  - [x] **Cache Integration:** `--render auto` saves to cache directory with versioning

- [x] **AI-Driven Audio Analysis** ✅ NEW
  - [x] **Parameter Suggestion:** `audio_to_strudel_params.py` analyzes original audio for optimal Strudel effects
  - [x] **Spectral Analysis:** Determines filter cutoffs, brightness levels
  - [x] **Dynamics Analysis:** Suggests compression, gain staging, distortion amounts
  - [x] **Timbre Matching:** Recommends FM synthesis, filter envelope parameters
  - [x] **Spatial Analysis:** Determines reverb size, delay times based on original
  - [x] **Audio Comparison:** `compare_audio.py` compares rendered vs original (spectral, rhythmic, timbral similarity)
  - [x] **Feedback Loop:** Comparison results improve renderer mix balance

- [ ] **Interactive Mode**
  - [ ] **Audio Preview:** Listen to extracted stem before generating code
  - [ ] **MIDI Preview:** Play back transcribed notes
  - [ ] **A/B Comparison:** Compare original and transcribed audio

- [ ] **Web UI Enhancements**
  - [ ] **Waveform Display:** Visual audio representation
  - [ ] **Piano Roll View:** See transcribed notes visually
  - [ ] **Real-time Editing:** Adjust notes in browser before export
  - [ ] **Direct Strudel Integration:** Send code directly to strudel.dygy.app

- [ ] **Batch Processing**
  - [ ] **Multiple Files:** Process entire folders
  - [ ] **Playlist Mode:** Process YouTube playlists
  - [ ] **Queue Management:** Background processing with notifications

---

## Phase 8: Platform & Distribution

_Making MIDI-grep accessible to more users._

- [ ] **Easy Installation**
  - [ ] **Single Binary:** Embed Python + models for zero-dependency install
  - [ ] **Homebrew Formula:** `brew install midi-grep`
  - [ ] **Docker Hub:** Pre-built images with all dependencies

- [ ] **Cloud/API**
  - [ ] **REST API:** Programmatic access for third-party apps
  - [ ] **WebSocket API:** Real-time streaming processing
  - [ ] **Rate Limiting & Auth:** Production-ready API infrastructure

- [ ] **Integrations**
  - [ ] **Browser Extension:** Extract from YouTube directly in browser
  - [ ] **VS Code Extension:** Process audio from editor
  - [ ] **Strudel Plugin:** Native integration with Strudel editor

---

## Phase 9: ML Model Customization

_Fine-tune transcription for specific genres and user samples._

- [ ] **Genre-Specific Models**
  - [ ] **Jazz Piano Model:** Train on jazz voicings, swing timing, blues notes
  - [ ] **Electronic/Synth Model:** Better detection of synth leads, arps, bass
  - [ ] **Classical Piano Model:** Handle complex classical dynamics and pedaling
  - [ ] **Lo-Fi/Hip-Hop Model:** Recognize sampled/chopped piano patterns

- [ ] **Custom Training Pipeline**
  - [ ] **User Sample Collection:** CLI to gather training pairs (audio + correct MIDI)
  - [ ] **Transfer Learning:** Fine-tune Basic Pitch on user's own recordings
  - [ ] **Model Export:** Save custom models for reuse
  - [ ] **A/B Testing:** Compare stock vs fine-tuned model accuracy

- [ ] **Training Data Tools**
  - [ ] **MIDI-Audio Alignment:** Tool to align existing MIDI with audio
  - [ ] **Annotation Helper:** Simple UI to correct transcription errors for training
  - [ ] **Dataset Builder:** Collect and organize training pairs

- [ ] **Model Management**
  - [ ] **Model Registry:** Store and switch between trained models
  - [ ] **`--model` Flag:** Select which model to use for extraction
  - [ ] **Model Sharing:** Export/import trained models

---

## Phase 10: Audio Similarity & Synthesis Quality 🔴 CRITICAL

_Fixing the core audio quality issues blocking high similarity scores._

> **Reframed (Jun 2026):** the goal is to raise the **honest similarity of *editable*
> output**, NOT similarity per se. Audio replay (playing the master/stems back) is
> **forbidden** as a deliverable — it scores high but fails the product. See
> `context/product/values.md` (V1–V5, anti-patterns A1–A4) and
> `context/spec/003-editable-strudel-generation/functional-spec.md` for the contract and
> acceptance criteria. Any item below that could be "satisfied" by replay is out of spec.

### 🔴 Critical (Blocking 80%+ Similarity)

- [x] **Fix Drum Synthesis** ✅ (Feb 2026)
  - [x] **808 Kick Frequency Balance:** Fixed - pitchEnd changed from 80Hz to 35Hz for proper sub-bass
  - [x] **Kick HPF Removed:** No longer filtering out sub-bass from kicks
  - [x] **Drum Mix Balance:** Rebalanced with drums 0.7x gain multiplier
  - [ ] **Snare Frequency:** Too much sub, need more mid crack (future)

- [x] **Fix Voice Gain Defaults** ✅ (Feb 2026)
  - [x] **Bass Gain:** 0.3 → 0.1 (was 4812% too loud, not too quiet!)
  - [x] **Mid Gain:** 1.0 → 0.6 (was dominating +31%)
  - [x] **Sub-Octave Gain:** 0.4 → 0.3 (reduced to balance)
  - [x] **Brazilian Funk:** lpf(100).gain(0.6) → lpf(400).gain(0.12)

- [x] **Fix Tempo Detection** ✅ (Feb 2026)
  - [x] **Half-Time Detection:** Fixed - now uses known BPM from synth_config.json
  - [x] **Octave Correction:** Fixed - compare_audio.py uses expected_bpm instead of re-detecting
  - [x] **Prior-Based Selection:** Implemented - original analysis BPM passed to comparison

- [x] **Fix Frequency Balance** ✅ (Feb 2026)
  - [x] **Fixed:** Bass was 4812% too loud → now 87.5% similarity
  - [x] **Achieved:** 81.4% weighted overall (target was 80%)
  - [x] **Solution:** lpf(100).gain(0.6) → lpf(400).gain(0.12)

### 🟠 High Priority (Blocking 85%+ Similarity)

- [x] **Genre-Specific Synthesis Configs** ✅ (Jun 2026)
  - [x] **Profile layer:** `scripts/python/synth_profiles.py` applies per-genre character on top of the analysis-derived `synth_config.json` (baseline stays audio-driven — genre only nudges gain/sub/master.hpf/transient). Plumbed via `analyze_synth_params.py --genre`, fed `result.Genre` from Go. Read by the existing `dist/` Node renderer (no TS revive needed).
  - [x] **Brazilian Funk:** bass gain ×1.25, sub_octave_gain 0.60, drums transient_boost 0.50, master.hpf 20
  - [x] **Electro Swing:** lighter sub (0.25), brighter highs (×1.10), high_shelf_boost +2dB, master.hpf 40
  - [x] **House/Techno:** punchy drums, sub_octave 0.40, sidechain depth 0.70-0.75
  - [x] **Lo-Fi:** highs rolled off (×0.70), modest sub, master.hpf 40
  - [x] **Phonk/DnB/Trance/Synthwave/Jazz/Classical:** character profiles added

- [ ] **Sub-Bass Synthesis** ✅ PARTIAL (Jun 2026)
  - [x] **Sub-Octave Mix:** genre profiles raise `sub_octave_gain` (0.6-0.65 for funk/phonk/dnb) and drop `master.hpf` to 20Hz — read by the `dist/` renderer
  - [x] **LLM bias:** iteration prompt rule 7 now steers bass to octave-1 / lower lpf / deeper sound when sub_bass is under target
  - [ ] **Dedicated 20-60Hz oscillator:** blocked — needs reviving the deleted `render-strudel-node.ts`; sub coverage currently via config + codegen instead

- [x] **ClickHouse Learning Application** ✅ (Feb 2026)
  - [x] **Apply Stored Knowledge:** Best code from ClickHouse now written to strudel_path
  - [x] **Genre Context Matching:** Query fetches across genres for universal learnings
  - [x] **Auto-Apply Best Configs:** Start from best known code, not defaults

- [x] **Genre-Aware Sound RAG** ✅ (Feb 2026)
  - [x] **`retrieve_genre_context()`:** Returns ~40-token compact sound palette per genre for LLM prompts
  - [x] **Prompt Injection:** Genre sounds injected into `ollama_codegen.py` and `ollama_agent.py`
  - [x] **Token Savings:** 800 → 40 tokens per LLM call (760 saved)
  - [x] **Reduced Hallucinations:** LLM only sees ~15 valid sounds instead of guessing from 196
  - [x] **Example Sounds:** Prompt examples use genre-appropriate palette (not hardcoded defaults)

- [ ] **LLM Improvement Effectiveness** ✅ PARTIAL (Jun 2026)
  - [ ] **29 iterations, still 64.6%:** LLM not understanding frequency fixes
  - [x] **Concrete Parameter Changes:** `_build_band_advice()` now emits exact per-voice gain multipliers (e.g. "multiply bassFx.gain() by 1.30") derived from `band_differences`; iteration RULE 6 tells the LLM to apply them. (Effectiveness vs the 64.6% plateau still to be measured on a real run.)
  - [x] **Regression Prevention:** Fixed --json --quiet flags for comparison parsing

- [x] **Per-Stem Comparison After AI** ✅ (Feb 2026)
  - [x] **Re-render stems:** Now re-renders with improved code after AI iterations
  - [x] **Bass was empty:** Fixed - Brazilian Funk template bass now renders

- [x] **Cache Key Identity** ✅ (Feb 2026)
  - [x] **Filename-based keys:** Changed from hash (file_785c...) to filename
  - [x] **Learning preservation:** Track identity preserved for ClickHouse learning

- [x] **Sidechain/Ducking for Bass** ✅ (Jun 2026)
  - [x] **Kick Ducks Bass:** Generated Strudel now carries the verified idiom — bass on `.orbit(2)`, kick fires `.duckorbit(2)`. Recorded faithfully by BlackHole (vs the deleted Node synth path). Injected into both `ollama_codegen.py` (first gen) and `ollama_agent.py` (iterations) prompts.
  - [x] **Configurable Depth:** per-genre `sidechain.depth` in `synth_profiles.py` (0.5-0.75 for funk/house/techno/dnb; 0 for jazz/lofi/swing) drives `.duckdepth()`
  - [x] **Attack/Release Timing:** `.duckattack(0.15)` (medium) emitted; methods confirmed valid and validator-safe

### ✅ SOLVED: BlackHole Recording (Feb 2026), SUPERSEDED 2026-10-19

> **Superseded (PR #20):** the BlackHole capture loses ~12% of samples and its rate relabel lowers every pitch by
> ~2.3–2.7 semitones, so the "100%" below never held. The default renderer is now the offline Strudel render
> (`render-strudel-offline.ts`); BlackHole is a `MIDIGREP_RENDERER=blackhole` cross-check. See Phase 11.

**Best approach for 100% audio similarity - record real Strudel playback instead of emulating synthesis.**

- [x] **BlackHole Virtual Audio Device:** Route browser audio to recorder via BlackHole 2ch
- [x] **Puppeteer Automation:** `record-strudel-blackhole.ts` opens strudel.dygy.app/embed, plays code, records via ffmpeg
- [x] **Multi-Output Device:** Audio MIDI Setup configuration for simultaneous playback + recording
- [x] **100% Similarity:** Captures exact Strudel audio output (no synthesis approximation)

**Files created:**
- `scripts/node/src/record-strudel-blackhole.ts` - Main BlackHole recorder
- `scripts/node/src/record-strudel-ui.ts` - Manual browser recording fallback

**Usage:** `node dist/record-strudel-blackhole.js input.strudel -o output.wav -d 30`

**Why this is better than Node.js synthesis:**
| Approach | Similarity | Effort |
|----------|------------|--------|
| Node.js synthesis | 72% max | Endless tuning |
| BlackHole recording | **100%** | One-time setup |

### 🟡 Medium Priority (Targeting 90%+ Similarity)

- [ ] **Real Sample Integration**
  - [ ] **808 Kit Samples:** Load actual TR-808 samples instead of synthesis
  - [ ] **Instrument Samples:** GM soundfont samples for more realistic timbre
  - [ ] **Granular Models by Default:** Use trained models when available

- [ ] **Drum Pattern Accuracy**
  - [ ] **Current:** 44% drums similarity
  - [ ] **Syncopation Detection:** Brazilian funk has specific off-beat patterns
  - [ ] **Hi-Hat Patterns:** Open/closed timing not captured well

- [ ] **Velocity Dynamics**
  - [ ] **Variable Velocity:** Currently all notes same loudness
  - [ ] **Ghost Notes:** Quiet notes between main hits
  - [ ] **Accent Patterns:** Downbeat emphasis

- [ ] **Saturation/Limiter Bass Preservation**
  - [ ] **tanh Clipping:** May be compressing bass transients
  - [ ] **Multiband Limiting:** Preserve bass while limiting mids/highs
  - [ ] **Soft Knee:** Gentler limiting curve

- [ ] **Master HPF Review**
  - [ ] **Current:** 30Hz cutoff may be too aggressive
  - [ ] **Brazilian Funk:** Needs sub-bass presence (lower to 20Hz)
  - [ ] **Genre-Specific:** Different HPF per genre

- [ ] **Swing Timing in Synthesis**
  - [ ] **Detected but Unused:** Swing ratio calculated but not applied
  - [ ] **Timing Offsets:** Apply swing to note start times
  - [ ] **Genre-Appropriate:** More swing for jazz, less for electronic

### 🟢 Lower Priority (Polish & Maintenance)

- [ ] **Code Refactoring**
  - [ ] **ai_improver.py:** 1619 lines → split into modules
  - [ ] **generate_report.py:** 2038 lines → template-based
  - [ ] **compare_audio.py:** 1397 lines → separate analysis functions

- [ ] **Test Coverage**
  - [ ] **compare_audio tests:** Verify MAE calculation
  - [ ] **renderer tests:** Verify frequency band output
  - [ ] **synthesis tests:** Verify voice gain balance

- [ ] **Per-Track Config Caching**
  - [ ] **Best Config Storage:** Cache winning synth config per track
  - [ ] **Genre Config Library:** Build up genre-specific defaults over time

- [ ] **Time Signature in Rendering**
  - [ ] **6/8 Feel:** Different pattern grouping
  - [ ] **3/4 Waltz:** Emphasis on beat 1

- [ ] **Chord Detection Usage**
  - [ ] **Harmonic Content:** Use detected chords in synthesis
  - [ ] **Bass Note Selection:** Follow chord roots

- [ ] **A/B Testing Framework**
  - [ ] **Automated Benchmarks:** Compare different configs
  - [ ] **Regression Tests:** Ensure changes improve similarity


---

## Phase 11: Editable Strudel, Honest Scoring, Generalization 🟢 ACTIVE

_The product as it is built now: `scripts/editable-pipeline.sh` (stages 1–10) turns a track into two editable pieces
(sample-instrument and synth), rendered offline, scored against `instrumental.wav`, gated by `eval/gate.py`. Specs:
`context/spec/003-editable-strudel-generation/`, `context/spec/004-second-reference-track/`. Current floors and
measured runs: `eval/thresholds.yaml` `modes:` and `eval/datasets/reference_tracks.yaml`._

### Shipped

- [x] **One-command editable pipeline + second reference track** (PR #15, spec 004)
- [x] **Per-bar env correction from section windows** (PR #16)
- [x] **Stage 10: a complete HTML report for every promoted version** (PR #17)
- [x] **Synth mode gets its own calibration pass** (PR #18)
- [x] **Time-aligned similarity + beat-a-different-song gate** (PR #19): overall = 0.5 static + 0.5 temporal,
  `--control` / `margin_over_chance` ≥ 0.02
- [x] **Note-aligned, pitch-verified instruments; offline renderer default; refined tempo; no vocals** (PR #20)
- [x] **Temporal alignment could lock one bar off — fixed** (PR #21)
- [x] **Stem-sample instruments fixed voice by voice** (PR #22): bass/melodic solo levels, drum one-shots, note shape
- [x] **Calibration memory records again; first-page render retry; synth loop table** (PR #23)
- [x] **Drums follow the track** (PR #24): kick profile, measured beat phase, render windows keep ducks and long one-shots
- [x] **Four reference tracks** (PR #25): Dumb Blond Bitches and Automotivo XM join Regime CLT and VAGABUNDO; floors
  re-derived by the same rule
- [x] **Deterministic, hang-proof offline renders** (PR #26): seeded engine (`determinism.ts`), hang watchdog, local
  sample cache; reference renders re-made
- [x] **Parallel renders per calibration iteration; cached reference side in `compare_audio`** (PR #27):
  `render_jobs.py`, `compare_cache.py`
- [x] **Docs refreshed to the current pipeline** (PR #28, #31: README + Architecture section)
- [x] **Calibration memory keeps step order across separate writes** (PR #29)
- [x] **Hang watchdog no longer counts a spinning page's CPU as progress** (PR #30)
- [x] **Genre: owner labels first, kNN over labelled tracks, honest CLAP, no foreign-genre floors** (PR #32); a label
  added after the first run reaches the track, five Dj Brunin XM tracks labelled (PR #35)
- [x] **Bass samples: silent grains never ship, loopable grains preferred, sample-layer lpf over sounding energy** (PR #33)
- [x] **yt-dlp carries a signed-in session past the bot check** (PR #34)
- [x] **Eight reference versions rebuilt on main; floors by the same rule** (PR #36: 0.85 / 0.84 sample-instrument,
  0.79 / 0.77 synth)
- [x] **Stage 3c stem repair: the 808 Demucs filed under drums plays as bass** (PR #37)
- [x] **Web UI codegen + `extract --render` on the real Strudel renderer; dead scripts removed** (PR #38)
- [x] **Hydra visuals over a painted scene, wired to the piece's patterns** (PR #39, spec 005; stage 11)
- [x] **Automatic genre labels: audio and published metadata must agree, no owner hints** (PR #40)
- [x] **A stem with no transcribed notes gets no instrument instead of stopping the run** (PR #41)
- [x] **(PR #42) Sound fixes:** bass notes the stem's f0 and chroma contradict get re-pitched, the 808 behind vocal bleed moves to
  the bass view (stage 3c rule v3), a loud bar never ends with no drum hit; the bass part and instrument come from the
  view when stage 3c moved anything
- [x] **(PR #42) Orchestrator:** self-diagnosis (`diagnose.py`, stage 12, RED flags vs the references), autopilot (`autopilot.py`:
  queue of failing tracks, remedies tried on throw-away copies, references once per batch, report in Russian),
  environment doctor, disk budget (`cache_budget.py`, stage 13), RAM guard for Ollama
- [x] **(PR #42) Calibration:** a warm start keeps its short budget only while cal1 reproduces its source's score
- [x] **(PR #42) Diagnosis judges per-stem metrics against the stage-3c view**; trials skip visuals and record what they moved
- [x] **(PR #47) Synth frequency balance:** sub/bass split as a continuous octave-up fraction, the split step isolated, master
  gain held by the loop, the synth bass layer follows the mix low end (Sem Aliança 0.732 -> 0.757, Creagina 0.793 -> 0.804 PASS,
  Tatuagem 0.750 -> 0.762, references held); renderer: system sleep is not a stall, the hang watchdog reads a page progress counter
- [x] **(PR #49) Sem Aliança synth to the floor:** kick-boom voice (the drums stem's sustained 808 fundamental as a sine on the
  kicks, scaled by the bass voice's measured level, 10th knob KB), a failing warm start that still improves gets the full
  budget, hats never raised over an already-bright high band (Sem 0.757 / 0.714 FAIL -> 0.811 / 0.776 PASS, VAGABUNDO
  0.846 -> 0.851, Regime 0.908 held)
- [x] **(PR #50) Tatuagem No Pescoço synth to the floor:** the synth drum machine's kick tuned per hit to the stem's 808
  (`drum_pitch` against the bank kick the engine renders, unread hits at the common reading) and DL, an 11th knob: a drum
  low-pass that closes while the mix `high` band is brighter than the original's (Tatuagem 0.769 / 0.786 FAIL -> 0.803 /
  0.815 PASS; references within noise, DL never engages on them)
- [x] **BibiBabydoll Melhor Sobrar synth to the floor:** tempo similarity compares the raw beat reads too (the octave
  correction turned 152 into 101.3; tempo 0.167 -> 1.0), LC - the 12th knob - sets the lead `.clip()` from the melodic solo's
  articulation, the hat layer plays the stem's hat rhythm with its level in the velocity (the drum stack's `.gain()` had
  replaced it), a track's memory rows at another tempo are no warm start, diagnosis reads the raw tempo. Adopted 150.012 BPM
  (the 112.5 stamp held 150-BPM quarters as 3 sixteenths): synth 0.737 / 0.72 FAIL -> v014 0.812 / 0.784 PASS; Tatuagem
  0.810 -> 0.819 with LC; references untouched (hats off, LC inside the dead band)
- [x] **(PR #52) A decided tempo survives restarts:** `eval/datasets/tempo_decisions.yaml` (committed; written by
  `--bpm` / an adopted autopilot trial, never by a `~trial` copy) outranks the extraction in every stamp and is re-applied
  at stage 1b each run; the Go cache merges into `metadata.json` instead of rewriting it (it wiped `bpm_decided`); no synth
  seed / lead-fit answer from a calibration at another tempo. All 19 tracks pinned at their stamped tempo.
- [x] **(PR #54) Disk preflight prunes the shortfall:** a cache under its budget on a disk short of a run's need is
  pruned by the shortfall (the 2026-11-18 batch stopped with 3.8 GB regenerable on disk); still refuses when only stems remain.
- [x] **(PR #56) Extract: CLAP genre, track metadata, no LLM in stage 1** (closes #12, #13): `--deep-genre` runs the CLAP
  detector (a certain verdict replaces the BPM window); Go writes bpm/key/duration/`genre_go` into the track metadata.json;
  `--codegen none` - stage 1 loaded mistral-small (~14 GB) beside Demucs and ran the 24 GB Mac out of RAM (2026-12-29);
  `yt-dlp[default]` for YouTube's n-challenge (a rebuilt venv got 403 on every download).
- [x] **(PR #57) Stage 8 reuses stage 7's analysis** (closes #14) when the inputs are byte-identical (provenance block in every compare JSON).
- [x] **(PR #58) `.lfo` / `.env` independent of chunk windows:** chunk origins on the 128-frame render grid (max abs 2563 -> 0 int16).
- [x] **(PR #59) Doctor launches the renderer's Chromium:** Node 26 + puppeteer 22 unzip left a 180 KB app; repaired with `ditto`.
- [x] **(PR #61) Stage 1 reruns when the stems carry no analysed bpm** (an extraction killed mid-run left none).
- [x] **(PR #63) Every voice on the song's beat grid; flat split steps spend no loop budget; relative stage-3c links:** SOLTEIRA sample-instrument 0.814 -> 0.837 (FAIL 0.85), synth 0.797 -> 0.826; references within noise.
- [x] **(PR #65) `MIDIGREP_HOSTING` sets the default hosting (r2 | local):** runs on the second Mac host the pack locally without the Cloudflare token.
- [x] **(PR #66) The riff keeps its re-strikes; per-note bass level from the stem:** SOLTEIRA sample-instrument 0.841 -> 0.848 / 0.853 (overall 0.002 under 0.85), synth 0.833 -> 0.847; references up (Taka sample +0.013, VAGABUNDO +0.007), Dumb synth -0.0025 (noise). Open: melodic-stem onset_f1 fell on the references.
- [x] **(PR #67) Tests check the bass cutoff and sub-split endpoints by rule:** they pinned numbers measured on the pre-wipe stems.
- [x] **(PR #68) Per-bar lead/chords low-pass from the melodic stem (open-only):** within noise on all five tracks; SOLTEIRA sample brightness 0.793 -> 0.819. Open: closing sweeps.

- [x] **(PR #70) Synth lead/chords timbre measured from the melodic stem:** one stock oscillator + up to three sines +
  `.noise()` instead of a preset; Taka synth 0.865 -> 0.881, SOLTEIRA / VAGABUNDO / Dumb within noise or up.
- [x] **(PR #71) Re-strike threshold from the track's own band-rise split; drum loud-bar fallback reads the whole stem.**
- [x] **(PR #72) Kick pitch per hit chosen by spectrum match among the stem's measured pitches:** Sem Aliança chroma
  0.42 -> 0.50.
- [x] **(PR #73) Several kick one-shots per track (3-19 medoids); localhost packs never served stale:** full runs, sample-
  instrument: Sem Aliança 0.836 -> 0.890 (FAIL -> PASS), Tatuagem 0.851 -> 0.879, Dumb Blond 0.872 -> 0.907, VAGABUNDO
  0.876 -> 0.888; Regime and Taka within noise.
- [x] **(PR #74) Offline renderer renders its windows in parallel lanes** (<= 1 LSB from the sequential path).
- [x] **(PR #75) Opt-in BS-RoFormer SW separator (`MIDIGREP_SEPARATOR=roformer-sw`):** cleaner stems on synthetic truth,
  finished pieces lower on 4 of 5 tracks - Demucs stays the default. A part with no verifiable sample has no voice
  instead of stopping the run.
- [x] **(PR #76) Opt-in knob optimizer (`--optimize N`, GP):** beyond noise on 1 of 8 acceptance runs (Dumb Blond synth
  0.817 -> 0.826); the damped loop already reaches the knobs' limit on most tracks.
- [x] **(PR #77) Per-bar drum and lead levels from the solo voices; closing lead filter opt-in (`--fx-close auto`):**
  references within noise; a curve that costs more than the noise is dropped.
- [x] **(PR #78) Synth timbre sine choice is rounding-proof across CPUs; CI python job 35 min.**
- [x] **(PR #80) MERT perceptual similarity reported beside the score (`comparison.perceptual`, not in the gate).**
- [x] **(PR #82) A `~trial` copy of a reference track is never its own chance control; bass transcription study (pYIN/CREPE/YourMT3+): Basic Pitch stays.**
- [x] **(PR #83) Several takes per lead pitch in sample-instrument (`--multisample auto`): overall within noise, MERT up on all 9 tracks; bass takes rejected.**
- [x] **(PR #85) Synth warm start from track features (median of the 5 nearest bests): 9 tracks, first render 0.773 -> 0.809, best 0.829 -> 0.852, renders 6.2 -> 4.9; sample-instrument keeps the neighbour start.**
- [x] **(PR #87) Synth drum machine chosen by score after BEST (4 extra renders): Tatuagem synth 0.829 -> 0.848 (LinnDrum), Taka 0.882 -> 0.889; others unchanged.**
- [x] **(PR #89) Diagnosis skips a stem that sounds in under the gate's silence fraction of the beats: Tatuagem REDs 10 -> 4 / 12 -> 4, scores unchanged.**
- [x] **(PR #90) Frame activity independent of 1-LSB noise, loudness-weighted mel/chroma; floors re-derived (owner approved): sample-instrument 0.88/0.87, synth 0.80/0.79.**
- [x] **(PR #92) Bass grains lose a previous note's head, kick variants end at foreign hits: SOLTEIRA sample-instrument 0.879/0.884 -> 0.884/0.891 (PASS, single render), Regime section +0.006; synth byte-identical.**
- [x] **(PR #94) Per-note bass detune measured on the stem (`bassTune`, within a semitone): VEM CÁ sample-instrument 0.876/0.888 -> 0.882/0.894 (PASS, single render), synth +0.008; VAGABUNDO synth +0.008; others within noise.**
### Open

- [ ] **Per-voice grid phase for the lead.** The drums already quantise on their measured beat phase; the lead needs the
  same, which first needs the onset detector's latency calibrated.
- [x] **Genre detection mislabels a retro wave / Polish electro track as brazilian_funk.** Fixed in PR #32 (+ #35). "Enter - Nigdy Więcej Wojny"
  was stamped brazilian_funk (CLAP score 0.484 vs lofi 0.431; on raw similarity it ranked third), so it was gated against
  brazilian_funk floors and a brazilian_funk control - its sample-instrument 0.834 "FAIL" is not a valid verdict. Fix in
  progress (`fix/genre-detection`): audio evidence first, a margin rule for uncertain picks, no foreign-genre floors.
- [x] **Bass on a constant-level stem** (found on that track; fixed in PR #33): notes end on a 0.3 dB wobble, loops sit in the grain's
  fade-out, the bass lpf comes from the median over rests; silent / loopless bass samples enter the pack. Fix in progress
  (`improve/bass-sustain`).
- [ ] **Mix brightness on "Enter - Nigdy Więcej Wojny"** (centroid 974 Hz vs 1706 Hz in the instrumental).
- [x] **Web UI codegen is broken:** `internal/server/jobs.go` still calls the deleted `ai_code_generator.py`. Fixed 2026-11-01:
  `internal/codegen` (shared with the CLI); a failed generation fails the job.
- [x] **`--deep-genre` is a no-op on `midi-grep extract`:** fixed (issue #12, branch `fix/extract-genre-metadata`):
  `internal/pipeline/deepgenre.go` calls `detect_genre_dl.py` with the analysed bpm; a certain verdict replaces the hard
  BPM-window heuristics, an uncertain/failed one falls back to them with a warning.
- [x] **Track `metadata.json` lacks bpm/key/duration at extraction (issue #13):** the Go cache now writes them plus `genre_go`;
  `pipeline_helpers.py stamp` reads them first and scrapes vNNN only for tracks an older binary extracted.
- [x] **Python requirements drift:** `demucs` (used by `separate.py`) is missing from `requirements.txt`, while `spleeter` is listed
  but imported nowhere; `essentia` is installed but `detect_genre_essentia.py` is unused. Fixed 2026-11-01: `spleeter` out;
  `demucs`, `torch`, `scipy`, `matplotlib`, `requests` (imported directly) in; the unused Essentia script deleted.
- [ ] **Stale comment in `auto-calibrate.sh`** ("Requires: BlackHole device"): left for the next real change to the driver,
  because the driver is part of the calibration code version and a comment edit would make every stored best rerun.
  (2026-11-01: the other "BlackHole render" headers and every dead `render-strudel-node.js` reference are fixed.)
- [x] **Modulators `.lfo` / `.env` race mid-render** in the offline renderer. Fixed 2026-12-29: not a callback race (renders were
  run-to-run identical) but chunk-origin dependence on the 128-frame render quantum; `alignPreFrames` + tests in `offline-determinism.test.mjs`.

---

## Future Ideas (Backlog)

_Ideas for future consideration, not yet prioritized._

- [ ] Real-time/streaming audio processing (live input)
- [ ] Collaborative features (share extractions)
- [ ] Chord chart generation with lyrics sync
- [ ] Comparison with existing transcriptions for accuracy benchmarking

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2024-02-01 | Initial roadmap with Phase 1 complete |
| 1.1 | 2024-02-01 | Added Phases 2-8 based on Strudel sound system analysis |
| 1.2 | 2026-02-01 | Phase 2 complete: Sound style presets with GM soundfonts |
| 1.3 | 2026-02-01 | Phase 5 complete: Dynamic Strudel output with per-voice effects, velocity dynamics, section detection |
| 1.4 | 2026-02-01 | Phase 5 enhanced: ADSR envelopes, multiple LFO shapes (perlin/saw/tri), style-specific FX (phaser/crush/coarse/vibrato/distort), pattern transforms (swing/degradeBy), proper .velocity() |
| 1.5 | 2026-02-01 | Phase 5 complete: Articulation (.clip), accumulation (.echo, .superimpose, .off), scale quantization helper |
| 1.6 | 2026-02-01 | FM synthesis (.fm, .fmh, .fmdecay, .fmsustain) for synth/electronic styles |
| 1.7 | 2026-02-01 | Tremolo and filter envelope for amplitude/filter modulation |
| 1.8 | 2026-02-01 | Sidechain/ducking effect for electronic style pumping |
| 1.9 | 2026-02-01 | Iter pattern transform for cyclic variation |
| 1.10 | 2026-02-01 | Jux pattern transform for synth stereo width |
| 1.11 | 2026-02-01 | Ply pattern transform for electronic bass density |
| 1.12 | 2026-02-01 | Sometimes/rarely modifiers for lofi variations |
| 1.13 | 2026-02-01 | Enhanced jazz style with off, sometimes/rarely |
| 1.14 | 2026-02-01 | Enhanced orchestral style with superimpose, off, sometimes |
| 1.15 | 2026-02-01 | Enhanced dynamics: accent patterns, range expansion, compressor |
| 1.16 | 2026-02-02 | Added layer(), echoWith(), cosine LFO from Strudel utilities |
| 1.17 | 2026-02-02 | Prettified code output: each method on its own line |
| 1.18 | 2026-02-02 | Raw synthesizer styles: raw, chiptune, ambient, drone using Strudel oscillators (sawtooth, square, triangle, sine) |
| 1.19 | 2026-02-02 | Sample-based styles: mallets (vibraphone/marimba), plucked (harp), keys (Salamander piano), pad (warm/choir), percussive (timpani) |
| 1.20 | 2026-02-02 | Genre-specific styles: synthwave (80s retro), darkwave (atmospheric), minimal (sparse), industrial (harsh), newage (ethereal) |
| 1.21 | 2026-02-02 | Advanced effects: slide/portamento, ftype (ladder/24db filter), orbit routing, begin/end sample position, speed control |
| 1.22 | 2026-02-02 | Style auto-detection: analyze BPM, key (minor/major), note density to auto-select jazz/soul/funk/electronic/house/trance |
| 1.23 | 2026-02-02 | Extended sound palette: supersaw, ZZFX synths (z_sawtooth, z_square, z_triangle), wavetables (wt_digital, wt_vgame), noise (white, pink, brown, crackle) |
| 1.24 | 2026-02-02 | Enhanced style effects: ring modulation, chorus, leslie, shape/saturation, pitch envelope for jazz/soul/funk/electronic |
| 1.25 | 2026-02-02 | Improved loop detection: 8-bar loops, lower confidence threshold (0.45), better pattern matching |
| 1.26 | 2026-02-02 | Aggressive note simplification: MaxChordSize=2, MaxNotesPerBeat=1, MergeThreshold=0.1 for clearer patterns |
| 1.27 | 2026-02-02 | Drum extraction: separate.py --mode, detect_drums.py, drum kit presets (TR-808/909, Linn, acoustic, lofi) |
| 1.28 | 2026-02-02 | Drum pattern generation: s() patterns with .bank(), .cut(1) for hi-hats, .room() for ambience |
| 1.29 | 2026-02-02 | Chord detection: identify major/minor/7th/9th/dim/aug/sus chords from MIDI notes |
| 1.30 | 2026-02-02 | Arrangement-based generation: arrange(), .voicings(), .set(chords), chord-derived parts |
| 1.31 | 2026-02-02 | Musical variations: .sometimesBy(), .lastOf(), .mask(), perlin.range() modulation |
| 1.32 | 2026-02-02 | Time signature detection: analyze beat accent patterns for 4/4, 3/4, 6/8, 2/4, 5/4, 7/8 |
| 1.33 | 2026-02-02 | Swing detection: eighth-note timing deviation analysis, swing ratio (1.0-2.0), .swing() effect |
| 1.34 | 2026-02-02 | Form analysis: detect AABA, ABA, AABB, verse-chorus, 12-bar blues from section patterns |
| 1.35 | 2026-02-02 | Separate output modes: --output-mode=stack/separate/named for hushable voices and let bindings |
| 1.36 | 2026-02-03 | Stem caching: cache by URL/file hash in .cache/stems/, auto-invalidate when scripts change |
| 1.37 | 2026-02-03 | Bar array output: let bass/mid/high/drums = [...] with effect functions, cat(...map()) for playback |
| 1.38 | 2026-02-03 | Drums in default output: drumsFx with bank(), s() patterns integrated in stack |
| 1.39 | 2026-02-03 | Chord mode: --chords flag for electronic/funk music using chord detection instead of note transcription |
| 1.40 | 2026-02-03 | Brazilian Funk auto-detection: scoring system for BPM 125-155, vocal-range notes, short durations, low bass → template generation |
| 1.41 | 2026-02-03 | Output caching with versioning: save Strudel code + metadata (v001, v002, ...) to .cache/stems/{key}/ |
| 1.42 | 2026-02-03 | Audio rendering: --render flag to synthesize WAV from patterns (kick, snare, hh, bass, synth voices) |
| 1.43 | 2026-02-03 | Block comment variations (/* */) for easier live coding uncommenting |
| 1.44 | 2026-02-03 | Multi-genre detection: separate functions for Brazilian funk, phonk, and retro wave |
| 1.45 | 2026-02-03 | Manual genre override: `--genre` flag to bypass auto-detection |
| 1.46 | 2026-02-03 | Deep learning genre detection: CLAP model via `--deep-genre` flag |
| 1.47 | 2026-02-03 | Render progress display: show [6/7] and [7/7] stages for audio rendering |
| 1.48 | 2026-02-03 | AI-driven mix parameters: audio_to_strudel_params.py analyzes original for effect suggestions |
| 1.49 | 2026-02-03 | Audio comparison: compare_audio.py for rendered vs original similarity scoring |
| 1.50 | 2026-02-03 | Render by default: `--render auto` is now default, use `--render none` to disable |
| 1.51 | 2026-02-03 | Stem quality presets: `--quality` flag with fast/normal/high/best options |
| 1.52 | 2026-02-03 | High-quality separation: htdemucs_ft model, TTA shifts, WAV output, GPU acceleration |
| 1.53 | 2026-02-06 | Node.js Strudel renderer with stem output (render_bass/drums/melodic.wav) |
| 1.54 | 2026-02-06 | Sound variety system: 67 drum machines, 128 GM instruments, 17 genre palettes |
| 1.55 | 2026-02-07 | Per-stem comparison charts and stem_comparison.json |
| 1.56 | 2026-02-08 | DAW-style HTML report with isolated Original/Rendered stem groups |
| 1.57 | 2026-02-08 | **CRITICAL FIX:** Similarity score now uses MAE (not cosine) - was hiding 20%+ band errors |
| 1.58 | 2026-02-08 | New weights: Freq Balance 40%, MFCC 20%, Energy 15%, Brightness 15%, Tempo/Chroma 5% |
| 1.59 | 2026-02-08 | ClickHouse learning storage with 130+ runs tracked |
| 1.60 | 2026-02-08 | LLM always runs all iterations (target 99% to ensure full analysis) |
| 1.61 | 2026-02-08 | **Phase 10 added:** Audio Similarity & Synthesis Quality roadmap with 23 issues |
| 1.62 | 2026-02-09 | **Agentic Ollama:** Persistent chat history, ClickHouse SQL queries, iteration memory |
| 1.63 | 2026-02-09 | **808 Kick Fix:** pitchEnd 80→35Hz for proper sub-bass, removed HPF from kicks |
| 1.64 | 2026-02-09 | Voice gain rebalancing: bass 0.6x, mids 0.5x, highs 0.4x, drums 0.7x |
| 1.65 | 2026-02-10 | **BlackHole Recording:** 100% accuracy via real Strudel playback recording (replaces synthesis emulation) |
| 1.66 | 2026-02-18 | **Iteration Stems + Shimmer Loading:** Batch Demucs on each iteration render → per-iteration melodic/drums/bass stems in report with mute buttons, shimmer skeleton loading animation |
| 1.67 | 2026-02-24 | **Genre-Aware Sound RAG:** `retrieve_genre_context()` injects ~15 genre-appropriate sounds into LLM prompts (800→40 tokens), reducing hallucinated sound names. Injected into `ollama_codegen.py` and `ollama_agent.py`. |
| 1.68 | 2026-06-22 | **Phase 10 batch (4 items):** (1) Concrete gain multipliers in LLM feedback (`_build_band_advice` → "multiply bassFx.gain() by X"); (2) Genre-specific synthesis profiles (`synth_profiles.py`, `analyze_synth_params.py --genre`, plumbed from Go) read by the `dist/` renderer; (3) Sub-bass via profile sub_octave_gain + master.hpf 20Hz + octave-1 prompt bias; (4) Sidechain ducking in generated Strudel (bass `.orbit(2)`, kick `.duckorbit(2).duckdepth().duckattack()`), per-genre depth. |
| 1.69 | 2026-10-29 | **Phase 11 added:** editable pipeline, rescaled score + different-song gate, offline deterministic renderer, four reference tracks (PRs #15–#27); BlackHole "100%" section marked superseded; open items listed |
| 1.70 | 2026-11-13 | Phase 11 caught up: PRs #28–#42 shipped (incl. orchestrator: diagnosis, autopilot, doctor, disk/RAM guards); genre-mislabel and constant-level-bass items closed |
