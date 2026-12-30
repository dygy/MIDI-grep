#!/usr/bin/env node
/**
 * OFFLINE Strudel render — the real superdough engine, no BlackHole, no real-time wait.
 *
 * Runs the same .strudel code the BlackHole recorder plays (setcps, await samples(...), `$:` blocks,
 * mini-notation) in a headless Chromium page that loads the pinned @strudel/web 1.3.0 IIFE bundle
 * (core/mini/tonal/transpiler 1.2.6 + webaudio 1.3.0 + superdough 1.3.0 inside), evaluates the code
 * with the REPL's own evaluate (no scheduler start), then calls the bundle's renderPatternAudio on
 * an OfflineAudioContext. Bar 0 is t=0, so NO leading-silence trim is applied (the recorder trims
 * because ffmpeg starts before Strudel loads).
 *
 * Usage: node dist/render-strudel-offline.js input.strudel -o out.wav -d 150 [--sample-rate 44100] [--allow-failed-samples]
 *
 * Chunks render in parallel "lanes" (a Chromium each, a fresh page per chunk) under a machine-wide lane budget
 * (render-slots.ts; MIDIGREP_RENDER_WORKERS overrides it); MIDIGREP_RENDER_PARALLEL=0 = one lane and 20 s chunks.
 *
 * Environment: MIDIGREP_RENDER_SAMPLE_CACHE=0 bypasses the on-disk sample cache (default on, dir MIDIGREP_RENDER_SAMPLE_CACHE_DIR or
 * <repo>/.cache/render-samples, freshness MIDIGREP_RENDER_SAMPLE_CACHE_TTL_S, see sample-cache.ts); MIDIGREP_RENDER_STALL_S overrides the
 * derived hang-watchdog limit; MIDIGREP_RENDER_TEST_HANG=chunk:N makes the first attempt of chunk N never return, chunk:N:freeze stops the whole browser process (watchdog test seams).
 */
import puppeteer from 'puppeteer';
import * as fs from 'fs';
import * as http from 'http';
import * as os from 'os';
import * as path from 'path';
import { createRequire } from 'module';
import { fileURLToPath } from 'url';
import { deterministicInitScript, PAGE_DETERMINISM_JS } from './determinism.js';
import { retried, chunkMargins, TAIL_CHECK_S, Ring, analyzeWav, checkRender, closeAllWithin, planChunks, expectedFrames, floatToWav16, overlapAdd, sampleFailures, triggerArgs, prerollPlan, alignPreFrames, quantumFrames, trimChunk, removeStaleOutput, commitOutput, isNetworkFailure, isOutageSampleFailure, isNetworkOutageFailure, netWaitBudgetS, nextNetWaitS, stallLimitS, watched, StallError, StepStats } from './offline-helpers.js';
import { SampleCache } from './sample-cache.js';
import { slotCount, parallelOn, defaultSlotDir, tryAcquire, acquire, Release } from './render-slots.js';

const SHIM = `const S = window.strudel;
export const { noteToMidi, freqToMidi, getSoundIndex, getAudioContext, registerSound, getParamADSR, getADSRValues, getPitchEnvelope, getVibratoOscillator } = S;`;
const SITE = 'https://strudel.dygy.app'; // same hosted sample maps the REPL prebake uses (BASE_URL "/")

const PAGE_HTML = String.raw`<!doctype html><meta charset="utf-8"><title>offline</title>
<script src="/strudel.js"></script>
<script>
window.__triggerArgs = ${triggerArgs.toString()};
window.__fontsP = import("/fontloader.mjs").then(m => m.registerSoundfonts);

window.__logs = [];
${PAGE_DETERMINISM_JS}
// Page-side progress for the hang watchdog: a counter that moves whenever the page does work the watchdog cannot see as a
// log line or sample bytes - every hap triggered, every orbit created, and every second of audio an OfflineAudioContext
// renders (a suspend at each second boundary bumps it and resumes; suspend/resume only pauses the graph between render
// quanta, the samples are unchanged). The watchdog's probe reads it; a page whose counter stands still is not progressing,
// however much CPU its browser burns or idles away.
window.__progress = 0;
{
  const sr = OfflineAudioContext.prototype.startRendering;
  OfflineAudioContext.prototype.startRendering = function () {
    for (let k = 1; k < this.length / this.sampleRate; k++) this.suspend(k).then(() => { window.__progress++; return this.resume(); }, () => { /* this quantum is already suspended by its owner, who resumes it */ });
    return sr.apply(this, arguments);
  };
}
document.addEventListener('strudel.log', e => window.__logs.push(String(e.detail && e.detail.message)));
for (const k of ['error', 'warn']) { const o = console[k].bind(console); console[k] = (...a) => { window.__logs.push(k + ': ' + a.map(String).join(' ')); o(...a); }; }
window.addEventListener('unhandledrejection', e => window.__logs.push('error: unhandledrejection ' + (e.reason && e.reason.message || e.reason)));
window.__getSlice = (i, n) => {
  window.__progress++;
  const u = window.__bytes.subarray(i, i + n); let s = '';
  for (let k = 0; k < u.length; k += 0x8000) s += String.fromCharCode.apply(null, u.subarray(k, k + 0x8000));
  return btoa(s);
};
// 1) init: engine + prebake + evaluate. Returns cps. The pattern stays in this page.
// the whole-pattern query is shared by the onset count, the density and the ring estimate of this page
window.__all = (cycles) => window.__allC === cycles ? window.__allH : (window.__allC = cycles, window.__allH = window.__pattern.queryArc(0, cycles, { _cps: window.__cps }));
window.__count = (cycles) => window.__all(cycles).filter(h => h.hasOnset()).length;
window.__density = (cycles) => { const n = Math.ceil(cycles - 1e-9), d = new Array(n).fill(0); for (const h of window.__all(cycles)) if (h.hasOnset()) { const c = Math.floor(h.whole.begin.valueOf() + 1e-9); if (c >= 0 && c < n) d[c]++; } return d; };
// Ring estimate per onset hap, in SECONDS: [onset, end of the audible voice]. A sample with no clip/loop/release plays its
// whole (speed-scaled) slice regardless of the hap length (superdough onTriggerSample: duration = sliceDuration), so a
// one-shot that is 14 s long rings 14 s; a synth or a held/looped sample ends with the hap + its release. A sample with a cut
// group (.cut(n)) is choked by the next sample of the same group (global across orbits, superdough keeps only the latest
// handle): its voice ends there (+ the 10 ms ramp), not at its slice end. Effect tails (reverb, delay) are NOT included: the
// caller adds its margin on top. Also returns [cycle, orbit] of every onset (the orbits an earlier hap created, per chunk) and
// the estimate's failures: a sample that cannot be fetched/decoded or any other exception leaves that voice at its hap length,
// which would truncate a long one-shot, so the caller must not ignore them.
window.__rings = async (cycles) => {
  const S = strudel, cps = window.__cps, out = [], dur = {}, errors = [];
  for (const h of window.__all(cycles)) {
    if (!h.hasOnset()) continue;
    window.__progress++;
    h.ensureObjectValue(); const v = h.value;
    const onset = h.whole.begin.valueOf() / cps, hapDur = h.duration / cps;
    let len = hapDur + (v.release ?? 0), cut = null;
    const name = v.bank && v.s ? v.bank + '_' + v.s : v.s;
    const snd = typeof name === 'string' ? S.getSound(name) : undefined;
    const bank = snd && snd.data && snd.data.type === 'sample' ? snd.data.samples : null;
    if (bank && v.speed !== 0) {
      if (v.cut !== undefined) cut = v.cut;
      try {
        const info = S.getSampleInfo(v, bank);
        if (dur[info.url] === undefined) dur[info.url] = (await S.getSampleBuffer(v, bank)).buffer.duration;
        const rate = info.playbackRate * (v.unit === 'c' ? dur[info.url] : 1);
        const slice = ((v.end ?? 1) - (v.begin ?? 0)) * dur[info.url] / rate;
        const sustained = v.clip != null || v.loop != null || v.release != null;
        len = Math.max(hapDur, sustained ? 0 : slice) + (v.release ?? 0);
      } catch (err) { errors.push(String(name) + ': ' + String(err && err.message || err)); }
    }
    out.push({ onset, end: onset + len, cycle: h.whole.begin.valueOf(), orbit: v.orbit ?? 1, cut, nudge: v.nudge ?? 0 });
  }
  const last = new Map(); // cut group -> latest sample voice before this one
  for (const e of out.slice().sort((x, y) => x.onset - y.onset)) {
    if (e.cut === null) continue;
    const prev = last.get(e.cut);
    if (prev) prev.end = Math.max(prev.onset, Math.min(prev.end, e.onset + e.nudge + 0.01));
    last.set(e.cut, e);
  }
  return { rings: out.map(e => [e.onset, e.end]), used: out.map(e => [e.cycle, e.orbit]), errors: [...new Set(errors)] };
};
window.__init = async (code, site) => {
  const S = strudel;
  const prebake = async () => {
    const o = { prebake: true };
    await Promise.all([
      S.registerZZFXSounds(),
      (async () => (await window.__fontsP)())(), // General-MIDI soundfonts (gm_*), as the site's prebake does
      S.samples(site + '/piano.json', undefined, o),
      S.samples(site + '/vcsl.json', undefined, o),
      S.samples(site + '/vsco2.json', undefined, { ...o, tag: 'orchestral' }),
      S.samples(site + '/tidal-drum-machines.json', 'github:ritchse/tidal-drum-machines/main/machines/', { ...o, tag: 'drum-machines' }),
      S.samples(site + '/uzu-drumkit.json', undefined, { ...o, tag: 'drum-machines' }),
      S.samples(site + '/mridangam.json', undefined, { ...o, tag: 'drum-machines' }),
    ]);
    const alias = await (await fetch(site + '/tidal-drum-machines-alias.json')).json();
    S.aliasBank(alias);
  };
  const repl = await S.initStrudel({ prebake });
  window.__installDeterminism(); // ducking scheduled at trigger time, reverb bookkeeping (determinism.ts)
  window.__logs.length = 0; // only count failures from evaluate/render, not init chatter
  // Compat shim: this bundled transpiler turns EVERY "double-quoted" string into mini(), including the
  // URL in samples("https://..."), which then fails to parse. Single-quoted strings are left alone, so
  // rewrite samples("<url>") -> samples('<url>') (same string, no other change to the code).
  let rewrites = 0;
  code = code.replace(/\bsamples\(\s*"([^"']*)"/g, (m, u) => { rewrites++; return "samples('" + u + "'"; });
  const pattern = await repl.evaluate(code, false);
  if (!pattern) throw new Error('evaluate returned no pattern (eval error): ' + window.__logs.join(' | '));
  window.__pattern = pattern; window.__cps = repl.scheduler.cps;
  window.__progress++; // the page is ready: from here on it reports its own progress (see window.__progress)
  return { cps: window.__cps, rewrites, countOnsets: undefined };
};
// 2a) single pass (reference): the bundle's own renderPatternAudio, download intercepted -> WAV bytes
window.__single = async (cycles, sampleRate, poly) => {
  const S = strudel; let blob = null;
  const create = URL.createObjectURL.bind(URL);
  URL.createObjectURL = b => { blob = b; return create(b); };
  HTMLAnchorElement.prototype.click = function () { /* swallow the download */ };
  const onsets = window.__pattern.queryArc(0, cycles, { _cps: window.__cps }).filter(h => h.hasOnset()).length;
  await S.renderPatternAudio(window.__pattern, window.__cps, 0, cycles, sampleRate, poly, false, 'offline');
  if (!blob) throw new Error('renderPatternAudio produced no blob');
  window.__bytes = new Uint8Array(await blob.arrayBuffer());
  return { bytes: window.__bytes.length, onsets, logs: window.__logs.slice(), errs: [] };
};
// 2b) one chunk: onsets from cycles [b,e) only, context extended by len frames (tail), same engine
// path as renderPatternAudio. The context's frame 0 is song frame startFrame-preFrames: haps with onsets in
// [preCycle,b) are PRE-ROLL — triggered so cut groups / orbit ducking see the previous chunk's ringing voices —
// and their audio (the first preFrames) is discarded by the caller. cycle is the hap's absolute cycle.
window.__chunk = async (b, e, sampleRate, startFrame, len, poly, preFrames, preCycle, nearCycle, ringingOnsets, usedOrbits) => {
  const S = strudel, cps = window.__cps, pattern = window.__pattern;
  const Ctrl = S.getSuperdoughAudioController().constructor; // class is not exported; reuse the live one's constructor
  const hap2value = h => { h.ensureObjectValue(); return h.value; };
  const ctxStartSec = (startFrame - preFrames) / sampleRate;
  try { await S.getAudioContext().close(); } catch (_) {}
  const off = new OfflineAudioContext(2, len, sampleRate);
  S.setAudioContext(off); S.setSuperdoughAudioController(new Ctrl(off));
  await S.initAudio({ maxPolyphony: poly, multiChannelOrbits: false });
  const byBegin = (x, y) => x.whole.begin.valueOf() - y.whole.begin.valueOf();
  // pre-roll = every onset in [nearCycle, b) (cut groups, ducking) + the OLDER onsets whose voice still sounds at b (ringingOnsets, seconds)
  const ringing = new Set(ringingOnsets.map(x => Math.round(x * 1e6)));
  const isPre = h => h.hasOnset() && h.whole.begin.valueOf() < b && (h.whole.begin.valueOf() >= nearCycle || ringing.has(Math.round((h.whole.begin.valueOf() / cps) * 1e6)));
  const pre = preFrames > 0 ? pattern.queryArc(preCycle, b, { _cps: cps }).filter(isPre).sort(byBegin) : [];
  const haps = pattern.queryArc(b, e, { _cps: cps }).sort(byBegin);
  // An orbit is created by the first hap that plays on it and then lives on, so a duck target (.duckorbit(n)) exists in
  // continuous playback from that hap on. A chunk starts mid-song: orbits that earlier haps of the pattern used must exist
  // here too, or a kick at the start of the window finds no target before the first hap of its own on that orbit.
  // A silent '-' hap goes through superdough's own orbit creation (it returns right after it). An orbit that NO earlier hap
  // used is still missing, as in continuous playback, and still fails loudly.
  // usedOrbits: the orbits of all earlier onsets, from the single whole-pattern pass of __rings (no re-query of [0, b) per chunk)
  for (const orbit of usedOrbits) { await S.superdough({ s: '-', orbit }, 0, 0, cps, 0); window.__progress++; }
  let onsets = 0; const errs = [];
  for (const hap of pre.concat(haps)) {
    if (!hap.hasOnset()) continue;
    const isMain = hap.whole.begin.valueOf() >= b;
    if (isMain) onsets++;
    const a = window.__triggerArgs(hap.whole.begin.valueOf(), cps, ctxStartSec);
    window.__progress++;
    try { await S.superdough(hap2value(hap), a.t, hap.duration / cps, cps, a.cycle); }
    catch (err) { const m = 'error: ' + (err && err.message || err) + ' hap=' + JSON.stringify(hap.value).slice(0, 160); window.__logs.push(m); if (errs.length < 2) errs.push(m); }
  }
  await window.__settleChildRenders(); // every reverb impulse response is in its convolver before the render starts
  const buf = await off.startRendering();
  const f = new Float32Array(len * 2); f.set(buf.getChannelData(0), 0); f.set(buf.getChannelData(1), len);
  window.__bytes = new Uint8Array(f.buffer);
  return { bytes: window.__bytes.length, onsets, logs: window.__logs.slice(), errs };
};
</script>`;

/** superdough duck(): webAudioTimeout(..., t - 0.01) - a hap must sit at least this far into the context (+ margin for rounding). */
const DUCK_GUARD_S = 0.02;

/** Serve every non-local GET of the page from the SampleCache; a failure with no cached copy aborts the request with a net error the outage logic recognises. */
async function installSampleCache(page: any, cache: SampleCache, localOrigin: string, tick: () => void) {
  await page.setRequestInterception(true);
  page.on('request', async (req: any) => {
    try {
      const u: string = req.url();
      if (!/^https?:/.test(u) || u.startsWith(localOrigin) || req.method() !== 'GET' || req.headers()['range']) { await req.continue(); return; }
      tick();
      try {
        const r = await cache.get(u);
        await req.respond({ status: r.status, contentType: r.contentType || undefined, headers: { 'access-control-allow-origin': '*' }, body: r.body });
      } catch (err: any) {
        console.log(`[SAMPLE-CACHE] ${u.slice(0, 120)}: ${String(err?.message ?? err).slice(0, 120)} (no cached copy)`);
        await req.abort(['timedout', 'namenotresolved', 'connectionrefused', 'connectionreset', 'internetdisconnected'].includes(err?.code) ? err.code : 'connectionreset');
      }
    } catch { /* page closed under the request */ }
  });
}

async function main() {
  const args = process.argv.slice(2);
  let input = '', outputPath = 'offline.wav', duration = 30, sampleRate = 44100, allowFailures = false;
  const parallel = parallelOn(process.env);
  // Shorter windows in parallel mode: ended voices stay connected until the context ends (determinism.ts), so a window's cost
  // grows faster than its length; 10 s windows also spread evenly over the lanes.
  let chunkSeconds = parallel ? 10 : 20, prerollSeconds = -1, maxChunkOnsets = 1200, tailSeconds = 4, maxPolyphony = 4096; // NOT the REPL's 128: offline, currentTime is 0 while every hap is scheduled, so the cap counts ALL voices and drops most of the music (measured rms 0.050 at 128 vs 0.099 at 4096 on 40 s of v004; BlackHole live = 0.100) // chunkSeconds 0 = single pass (reference)
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '-o') outputPath = args[++i];
    else if (args[i] === '-d') duration = parseFloat(args[++i]);
    else if (args[i] === '--sample-rate') sampleRate = parseInt(args[++i], 10);
    else if (args[i] === '--chunk-seconds') chunkSeconds = parseFloat(args[++i]);
    else if (args[i] === '--max-chunk-onsets') maxChunkOnsets = parseInt(args[++i], 10);
    else if (args[i] === '--max-polyphony') maxPolyphony = parseInt(args[++i], 10);
    else if (args[i] === '--tail-seconds') tailSeconds = parseFloat(args[++i]);
    else if (args[i] === '--preroll-seconds') prerollSeconds = parseFloat(args[++i]);
    else if (args[i] === '--allow-failed-samples') allowFailures = true;
    else if (!input) input = args[i];
  }
  if (!input || !fs.existsSync(input)) { console.error('Usage: render-strudel-offline <file.strudel> -o out.wav -d <seconds>'); process.exit(2); }
  if (!(duration > 0)) { console.error('ERROR: -d must be > 0'); process.exit(2); }
  if (prerollSeconds < 0) prerollSeconds = tailSeconds; // pre-roll covers the same window the tail margin does
  removeStaleOutput(outputPath); // a file from an earlier render must never survive a failed one
  const code = fs.readFileSync(input, 'utf8');
  const require = createRequire(import.meta.url);
  // MIDIGREP_STRUDEL_BUNDLE=<path to an @strudel/web-compatible dist/index.js> selects another engine build (e.g. the
  // fork with the master bus); unset = the pinned npm @strudel/web. The choice is logged ("Engine: ... [source]").
  const envBundle = (process.env.MIDIGREP_STRUDEL_BUNDLE || '').trim();
  const bundlePath = envBundle ? path.resolve(envBundle) : path.join(path.dirname(require.resolve('@strudel/web/package.json')), 'dist', 'index.js');
  if (envBundle && !fs.existsSync(bundlePath)) { console.error(`ERROR: MIDIGREP_STRUDEL_BUNDLE=${envBundle}: no such file`); process.exit(2); }
  const sfDir = path.dirname(require.resolve('@strudel/soundfonts/package.json'));
  const engineVersions = ['@strudel/web', '@strudel/core', '@strudel/webaudio', 'superdough', '@strudel/soundfonts']
    .map(p => { try { return `${p}@${JSON.parse(fs.readFileSync(path.join(path.dirname(require.resolve('@strudel/web/package.json')), '..', '..', p, 'package.json'), 'utf8')).version}`; } catch { return `${p}@?`; } });
  console.log(`Engine: bundle ${bundlePath} [${envBundle ? 'MIDIGREP_STRUDEL_BUNDLE' : 'npm @strudel/web'}] (${envBundle ? 'versions of the npm packages are NOT this bundle: ' : ''}${engineVersions.join(', ')}); site sample maps from ${SITE}; GM soundfonts from the pinned package via https://felixroos.github.io/webaudiofontdata/sound (the site's default)`);

  const server = http.createServer((req, res) => {
    const js = (body: string | Buffer) => { res.writeHead(200, { 'content-type': 'text/javascript' }); res.end(body); };
    if (req.url === '/strudel.js') { res.writeHead(200, { 'content-type': 'text/javascript' }); fs.createReadStream(bundlePath).pipe(res); }
    else if (req.url === '/gm.mjs') js(fs.readFileSync(path.join(sfDir, 'gm.mjs')));
    else if (req.url === '/strudel-shim.mjs') js(SHIM);
    // the pinned package's own fontloader, only the bare imports are pointed at the bundle's exports
    else if (req.url === '/fontloader.mjs') js(fs.readFileSync(path.join(sfDir, 'fontloader.mjs'), 'utf8').replace(/from '@strudel\/(core|webaudio)'/g, "from '/strudel-shim.mjs'"));
    else { res.writeHead(200, { 'content-type': 'text/html' }); res.end(PAGE_HTML); }
  });
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  const port = (server.address() as any).port;

  // Run-to-run determinism (determinism.ts): a fixed seed installed before any bundle code runs; MIDIGREP_RENDER_SEED
  // changes it, MIDIGREP_RENDER_DETERMINISTIC=0 restores the unseeded engine (A/B and the regression test only).
  const deterministic = (process.env.MIDIGREP_RENDER_DETERMINISTIC ?? '1') !== '0';
  const renderSeed = Number.parseInt(process.env.MIDIGREP_RENDER_SEED ?? '1', 10) >>> 0;
  console.log(`Determinism: ${deterministic ? `seeded (MIDIGREP_RENDER_SEED=${renderSeed}), ducking scheduled at trigger time, reverb IR awaited` : 'OFF (MIDIGREP_RENDER_DETERMINISTIC=0)'}`);
  const t0 = Date.now();
  // EVERY browser this run launches (all lanes, initial + crash relaunches) is tracked and closed at the end.
  const launched: any[] = [];
  const MAX_LAUNCHES = 3;   // same budget as a crashed render step (MAX_ATTEMPTS below)
  const launch = async () => {
    const b = await retried(() => puppeteer.launch({ headless: true, protocolTimeout: 900000, args: ['--no-sandbox', '--autoplay-policy=no-user-gesture-required', '--disable-web-security'] }),
      MAX_LAUNCHES, (k, e) => console.log(`[CRASH] browser launch attempt ${k}/${MAX_LAUNCHES}: ${String(e?.message ?? e).slice(0, 160)}`));
    launched.push(b); return b;
  };
  let exit = 0;
  // ---- liveness (hang watchdog, see stallLimitS in offline-helpers.ts) and the on-disk sample cache ------------------------
  const ticks = new Set<() => void>(); // one per lane: bytes arriving in the shared cache are progress of whichever lane asked
  const stats: StepStats = { slowestStepS: 0, slowestRate: 0 };
  const stallOverride = Number.parseFloat(process.env.MIDIGREP_RENDER_STALL_S ?? '');
  const stallS = (audioS: number) => stallLimitS(stats, audioS, stallOverride);
  const cacheOn = (process.env.MIDIGREP_RENDER_SAMPLE_CACHE ?? '1') !== '0';
  const cacheDir = process.env.MIDIGREP_RENDER_SAMPLE_CACHE_DIR || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..', '.cache', 'render-samples');
  const ttlS = Number.parseFloat(process.env.MIDIGREP_RENDER_SAMPLE_CACHE_TTL_S ?? '600');
  const sampleCache = cacheOn ? new SampleCache({ dir: cacheDir, ttlS: Number.isFinite(ttlS) && ttlS >= 0 ? ttlS : 600, stallMs: () => stallS(0) * 1000, onActivity: () => ticks.forEach(t => t()), log: m => console.log(m) }) : null;
  console.log(cacheOn ? `Sample cache: ${cacheDir} (revalidated after ${ttlS} s; MIDIGREP_RENDER_SAMPLE_CACHE=0 bypasses)` : 'Sample cache: OFF (MIDIGREP_RENDER_SAMPLE_CACHE=0)');
  const cpuSessions = new WeakMap<any, any>();
  const browserCpuS = async (b: any): Promise<number> => {   // CPU seconds of every process of this browser; answered by the browser process, so a hung page does not block it
    let s = cpuSessions.get(b); if (!s) { s = await b.target().createCDPSession(); cpuSessions.set(b, s); }
    return ((await s.send('SystemInfo.getProcessInfo')).processInfo as any[]).reduce((a, p) => a + p.cpuTime, 0);
  };
  const testHang = /^chunk:(\d+)(:freeze|:spin)?$/.exec(process.env.MIDIGREP_RENDER_TEST_HANG ?? '');
  let hung = false;
  let aborted = false; // a lane has failed for good: the others stop instead of relaunching their killed browsers
  /** One lane: its own browser, watchdog, crash / outage retries. A stall kills this lane's browser only. */
  const makeLane = () => {
    let browser = null as unknown as Awaited<ReturnType<typeof puppeteer.launch>>;
    let lastProgress = Date.now();
    const tick = () => { lastProgress = Date.now(); };
    ticks.add(tick);
    // Browser CPU is credited only while no page reports its own progress yet (a page opening, loading scripts and samples).
    // Once a page's window.__progress has left 0 (its __init finished), only that counter moving is progress: an idle or hung browser plus this probe
    // measured 1.3-2.8 % of a core on this Mac, so the CPU rule ticked on random crossings and a hung chunk was found after
    // 13 s..925 s instead of the derived limit.
    const CPU_BUSY = 0.02; // a browser using more than 2 % of one core is doing something; an idle/hung one is below (idle measured ~0.3 %)
    /** Run one page call under the watchdog; `audioS` = seconds of audio it renders (0 for a call with no audio). Stats feed later limits. */
    /** `counted` = false for a step whose work the page cannot count (the bundle's own renderPatternAudio triggers its haps itself): CPU stays credited. */
    const wd = async <T>(label: string, audioS: number, fn: () => Promise<T>, counted = true): Promise<T> => {
      const t = Date.now(); tick();
      let lastCpu = -1, lastAt = t, polling = false, probing = false, lastAnswer = t, paced = false, lastCount = -1;
      // CPU use alone is not progress: a page spinning in a busy loop burns a core for ever (a render that hung this way was only
      // noticed by protocolTimeout, 900 s). So the page's main thread must also ANSWER a trivial evaluate; the answer is not progress
      // by itself (an idle page waiting for ever must still stall), it only stops CPU from being credited. The probe is never
      // awaited by the watchdog: a probe that hangs (page or browser frozen) just stays pending, and the timer below fires on its own.
      const poll = setInterval(() => {
        if (!probing) {
          probing = true;
          Promise.resolve().then(async () => {
            let count = 0;
            for (const pg of await browser.pages()) { const c = await pg.evaluate(() => (window as any).__progress); if (typeof c === 'number') count += c; }
            lastAnswer = Date.now();
            // paced once a live page has started reporting (its counter left 0 when __init finished); before that - a page still
            // loading its scripts and samples - the browser's CPU is the only sign of life it gives
            paced = counted && count > 0;
            if (paced && count !== lastCount && lastCount >= 0) tick();
            lastCount = count;
            probing = false;
          }).catch(() => { probing = false; });
        }
        if (polling || paced) return; polling = true;
        browserCpuS(browser).then(c => { const n = Date.now(); if (lastCpu >= 0 && (c - lastCpu) > CPU_BUSY * ((n - lastAt) / 1000)) tick(); lastCpu = c; lastAt = n; }).catch(() => { /* browser gone: the call fails by itself */ }).finally(() => { polling = false; });
      }, 1000);
      try {
        const v = await watched(fn, { label, limitS: stallS(audioS), lastProgress: () => Math.min(lastProgress, lastAnswer), onStall: () => { console.log(`[STALL] ${label}: no progress, killing the browser`); browser.process()?.kill('SIGKILL'); } });
        const wall = (Date.now() - t) / 1000;
        stats.slowestStepS = Math.max(stats.slowestStepS, wall); if (audioS > 0) stats.slowestRate = Math.max(stats.slowestRate, wall / audioS);
        return v;
      } catch (e) {
        if (e instanceof StallError) await Promise.race([new Promise(r => browser.once('disconnected', r)), new Promise(r => setTimeout(r, 3000))]);
        throw e;
      } finally { clearInterval(poll); }
    };
    // A render step that dies with the page/browser ("Target closed") is retried on a fresh page (and a fresh
    // browser if it is gone). Every attempt is reported with WHAT it held; after MAX_ATTEMPTS it fails loudly.
    const MAX_ATTEMPTS = 3;
    const quickClose = async (pg: any) => pg && Promise.race([pg.close().catch(() => {}), new Promise(r => setTimeout(r, 5000))]); // a dead page's close() must not hang the run
    // NETWORK outages (net::ERR_INTERNET_DISCONNECTED / TIMED_OUT / ... seen in the browser console, or in the error) are NOT
    // crashes: they are waited out with exponential backoff (5 s, 10 s, ... cap 60 s) for a total of MIDIGREP_RENDER_NET_WAIT_S
    // seconds (default 1800; 0 = fail at once), logged each time, then retried on a fresh page. They do not use up MAX_ATTEMPTS.
    // Anything else keeps the fail-loudly path; the WAV is still only written after every check passed.
    const netBudgetS = netWaitBudgetS(process.env.MIDIGREP_RENDER_NET_WAIT_S);
    let netEvents = 0, netWaitedS = 0;
    const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
    const attempt = async <T>(label: string, held: string, fn: () => Promise<T>, sampleLogs?: (v: T) => string[]): Promise<T> => {
      for (let k = 1, net = 0; ; ) {
        const ev0 = netEvents;
        try {
          const v = await fn();
          // a sample that failed to load while the network was down renders silently wrong: treat as network, retry
          const bad = sampleLogs ? sampleFailures(sampleLogs(v)) : [];
          const loadBad = bad.filter(isOutageSampleFailure); // only a failed load/fetch is attributable to the outage, not any logged failure
          if (loadBad.length && netEvents > ev0) throw new Error(`sample load failed during network outage: ${loadBad[0]}`);
          return v;
        } catch (err: any) {
          if (aborted) throw err;
          const isNet = isNetworkOutageFailure(String(err.message), netEvents - ev0); // the attempt's OWN failure decides, not stray network noise
          if (isNet) {
            const w = nextNetWaitS(net, netWaitedS, netBudgetS);
            console.log(`[NETWORK] ${label} (${held}): ${err.message.slice(0, 160)}; browser ${browser.connected ? 'alive' : 'gone'}; ` +
              (w > 0 ? `waiting ${w} s (outage retry ${++net}, ${netWaitedS.toFixed(0)}/${netBudgetS} s of MIDIGREP_RENDER_NET_WAIT_S used)` : `wait budget ${netBudgetS} s (MIDIGREP_RENDER_NET_WAIT_S) exhausted`));
            if (w <= 0) throw new Error(`${label} failed: network outage lasted beyond ${netBudgetS} s (${held}): ${err.message}`);
            await sleep(w * 1000); netWaitedS += w;
            if (!browser.connected) browser = await launch();
            continue;
          }
          console.log(`[CRASH] ${label} (${held}) attempt ${k}/${MAX_ATTEMPTS}: ${err.message}; browser ${browser.connected ? 'alive' : 'gone'}`);
          if (k >= MAX_ATTEMPTS) throw new Error(`${label} failed ${MAX_ATTEMPTS}x (${held}): ${err.message}`);
          k++;
          if (!browser.connected) browser = await launch();
        }
      }
    };
    const openPage = async () => {
      const page = await browser.newPage();
      if (deterministic) await page.evaluateOnNewDocument(deterministicInitScript(renderSeed)); // before ANY page script, in every page
      page.on('error', e => console.log(`[PAGE CRASH] ${e.message}`));
      page.on('pageerror', e => console.log(`[PAGE ERROR] ${e.message}`));
      page.on('console', m => { tick(); const t = m.text(); if (isNetworkFailure(t)) netEvents++; if (process.env.OFFLINE_VERBOSE || /error|fail/i.test(t)) console.log(`[BROWSER] ${t.slice(0, 200)}`); });
      if (sampleCache) await installSampleCache(page, sampleCache, `http://localhost:${port}/`, tick);
      await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
      return page;
    };
    const fetchBytes = async (page: any, n: number): Promise<Buffer> => {
      const parts: Buffer[] = [];
      for (let o = 0; o < n; o += 3 * 1024 * 1024) parts.push(Buffer.from(await page.evaluate((i: number, k: number) => (window as any).__getSlice(i, k), o, 3 * 1024 * 1024), 'base64'));
      return Buffer.concat(parts);
    };
    return {
      wd, attempt, openPage, quickClose, fetchBytes,
      ready: async () => { if (!browser?.connected) browser = await launch(); },
      kill: () => browser?.process()?.kill('SIGKILL'),
      close: async () => { if (browser) await closeAllWithin([{ close: () => browser.close(), kill: () => browser.process()?.kill('SIGKILL') }], 5000); },
      suspend: () => browser?.process()?.pid,
    };
  };
  let planSlot: Release | null = null;
  let stopWarming = async () => {};
  try {
    // the first page is opened inside an attempt: its navigation can time out like any later one (a stalled
    // remote script/sample map holds 'load'), and that must be waited out, not fail the render outright
    const slots = parallel ? slotCount(process.env, os.cpus().length, os.totalmem()) : 1;
    const slotDir = process.env.MIDIGREP_RENDER_SLOT_DIR || defaultSlotDir();
    const main0 = makeLane();
    const { wd, attempt, openPage, quickClose, fetchBytes } = main0;
    if (parallel) planSlot = await acquire(slotDir, slots);
    await main0.ready();
    // The other lanes start their browser and a ready page while this one plans (count, density, ring estimate). A lane
    // that finds no free slot, or whose warm-up fails, starts when it takes its first window.
    const warm = async (lane: ReturnType<typeof makeLane>) => {
      const slot = tryAcquire(slotDir, slots);
      if (!slot) return { lane, slot: null as Release | null, page: null as any };
      let page: any = null;
      try {
        await lane.ready();
        await lane.wd('warm-up', 0, async () => { page = await lane.openPage(); await page.evaluate((c: string, site: string) => (window as any).__init(c, site), code, SITE); });
      } catch (err: any) { if (!aborted) console.log(`[WARM] lane warm-up failed (${String(err.message).slice(0, 120)}); it starts on its first window`); await lane.quickClose(page); page = null; }
      return { lane, slot, page };
    };
    const extra = parallel && chunkSeconds > 0 ? Math.min(slots, Math.ceil(duration / chunkSeconds)) - 1 : 0;
    const warming = Array.from({ length: Math.max(0, extra) }, () => warm(makeLane()));
    stopWarming = async () => { for (const w of await Promise.all(warming)) w.slot?.(); };
    let page = await attempt('open', 'first page', () => wd('open', 0, openPage));
    let initTry = 0;
    const init: any = await attempt('init', 'first page', async () => { if (initTry++ > 0) { await quickClose(page); page = await openPage(); } return wd('init', 0, () => page.evaluate((c, site) => (window as any).__init(c, site), code, SITE)); });
    const cps: number = init.cps, cycles = duration * cps;
    const total = Math.floor((cycles / cps) * sampleRate);
    console.log(`samples("url") rewritten to single quotes: ${init.rewrites}`);
    console.log(`cps ${cps} (${(cps * 240).toFixed(2)} BPM @4/4), ${cycles.toFixed(2)} cycles`);
    // every page call is an attempt: a stall or a dead page on these whole-pattern queries is retried on a fresh, initialised page
    // like any later step (2026-11-13: a 'density' stall failed the render outright - no [CRASH] retry)
    const reopened = async () => { await quickClose(page); page = await openPage(); await wd('init', 0, () => page.evaluate((c, site) => (window as any).__init(c, site), code, SITE)); };
    let countTry = 0;
    const expectedOnsets: number = await attempt('count', 'whole pattern', async () => {
      if (countTry++ > 0) await reopened();
      return wd('count', 0, () => page.evaluate((cy) => (window as any).__count(cy), cycles));
    });
    const logs: string[] = []; const errs: string[] = [];
    let onsets = 0, chunks = 0, tailEndPeak = 0, tailEndChunk = 0, wav: Buffer;
    if (!(chunkSeconds > 0)) {
      console.log(`Rendering ${duration} s offline at ${sampleRate} Hz (single pass) ...`);
      const r: any = await wd('single pass', duration, () => page.evaluate((cy, sr, po) => (window as any).__single(cy, sr, po), cycles, sampleRate, maxPolyphony), false);
      wav = await fetchBytes(page, r.bytes); onsets = r.onsets; logs.push(...r.logs); chunks = 1;
    } else {
      // Chunked: one FRESH PAGE per chunk. superdough pools audio nodes at module level and returns
      // them keyed without regard to context, so a second OfflineAudioContext in the same page
      // reuses nodes of the first ("cannot connect to an AudioNode belonging to a different audio
      // context"); a new page also frees all decoded buffers/graphs (page memory grew ~1.1 GB for 150 s).
      let densityTry = 0;
      const density: number[] = await attempt('density', 'whole pattern', async () => {
        if (densityTry++ > 0) await reopened();
        return wd('density', 0, () => page.evaluate((cy) => (window as any).__density(cy), cycles));
      });
      // ring estimate + orbit usage in ONE pass over the pattern. A failure of the estimate (a sample that cannot be fetched, any exception)
      // leaves a voice at its hap length and would truncate a long one-shot: it is retried like any render step (a network outage is waited
      // out) and then fails the render, unless --allow-failed-samples, which only warns.
      let ringTry = 0; // a failed sample fetch stays cached in its page, so a retry needs a fresh one
      const est: { rings: number[][]; used: number[][]; errors: string[] } = await attempt('ring estimate', 'whole pattern', async () => {
        if (ringTry++ > 0) await reopened();
        const x = await wd('ring estimate', duration, () => page.evaluate((cy) => (window as any).__rings(cy), cycles));
        if (x.errors.length && !allowFailures) throw new Error(`ring estimate failed for ${x.errors.length} sound(s), their one-shot would be cut at the hap length: ${x.errors.slice(0, 3).join(' | ')}`);
        return x;
      });
      if (est.errors.length) console.log(`[RING] estimate failed (allowed by --allow-failed-samples), these voices are cut at the hap length: ${est.errors.slice(0, 3).join(' | ')}`);
      const rings: Ring[] = est.rings.map(([begin, end]) => ({ begin, end }));
      const wins = planChunks(density, cycles, Math.max(1, Math.round(chunkSeconds * cps)), maxChunkOnsets);
      console.log(`Rendering ${duration} s offline at ${sampleRate} Hz (chunked: ${wins.length} windows, <= ${Math.max(1, Math.round(chunkSeconds * cps))} cycles and <= ${maxChunkOnsets} onsets each, ${tailSeconds} s effect-tail margin past each voice's end (longest ring ${Math.max(0, ...rings.map(r => r.end - r.begin)).toFixed(2)} s), ${prerollSeconds} s minimum pre-roll, fresh page each, ${parallel ? `up to ${Math.min(slots, wins.length)} lanes of ${slots} machine-wide` : 'sequential: MIDIGREP_RENDER_PARALLEL=0'}) ...`);
      const L = new Float32Array(total), R = new Float32Array(total);
      // Lanes take the windows in order. Each window owns a disjoint frame range, so the order of completion does not matter.
      const chunkLogs: string[][] = [], chunkErrs: string[][] = [];
      let next = 0, failure: any = null;
      const done = () => failure !== null || next >= wins.length;
      // the planning page is spent (ring estimate decoded into it); its lane becomes lane 0
      await quickClose(page);
      const runLane = async (lane: ReturnType<typeof makeLane>, slot: Release | null, ready: any = null) => {
        try {
          while (!done()) {
            if (parallel && !slot) slot = await acquire(slotDir, slots, done);
            if (done()) break;
            const ci = next++;
            await lane.ready();
            let page: any = ready, warm = ready !== null; // a warm-up page serves the first window, a retry gets a fresh one
            ready = null;
            const [b, e] = wins[ci];
            const startFrame = Math.floor((b / cps) * sampleRate);
            const m = chunkMargins(rings, b / cps, e / cps, tailSeconds, prerollSeconds);
            const plan = prerollPlan(b, startFrame, cps, sampleRate, m.prerollSeconds);
            const { preCycle } = plan;
            // lead-in: superdough's duck() schedules its gain ramp with stop(t - 0.01), which throws for a ducking hap at context
            // time < 0.01 s (a pre-roll hap at the window start, or a kick at t = 0). The context starts a few ms earlier so no hap does.
            const preFrames = alignPreFrames(startFrame, plan.preFrames) + quantumFrames(DUCK_GUARD_S, sampleRate); // both on the 128-frame render grid (alignPreFrames)
            const nextStart = ci + 1 < wins.length ? Math.floor((wins[ci + 1][0] / cps) * sampleRate) : total;
            const keep = nextStart - startFrame; // this chunk owns [startFrame, nextStart); later chunks re-trigger its ringing voices as pre-roll
            // the context ends fx seconds after the window: voices still sounding there are re-triggered by the next chunk, which renders their end
            const len = preFrames + Math.max(1, Math.round(((e - b) / cps) * sampleRate + m.tailSeconds * sampleRate));
            const held = `${density.slice(b, Math.ceil(e)).reduce((x, y) => x + y, 0)} haps over cycles [${b.toFixed(2)}, ${e.toFixed(2)}), ctx ${len} frames (${m.tailSeconds} s past the window)`;
            let heapMb = 0;
            const { r, raw } = await lane.attempt(`chunk ${ci + 1}/${wins.length}`, held, () => lane.wd(`chunk ${ci + 1}/${wins.length}`, (e - b) / cps, async () => {
              if (!warm) { await lane.quickClose(page); page = await lane.openPage(); await page.evaluate((c: string, site: string) => (window as any).__init(c, site), code, SITE); }
              warm = false;
              if (testHang && Number(testHang[1]) === ci + 1 && !hung) { hung = true; if (testHang[2] === ':spin') await page.evaluate(() => { for (;;) { /* busy */ } }); else if (testHang[2]) process.kill(lane.suspend()!, 'SIGSTOP'); else await new Promise(() => {}); } // test seams: an evaluate that never returns; ':freeze' = the whole browser process stopped (SIGSTOP), so the page AND every CDP call, the CPU probe included, hang
              const rr: any = await page.evaluate((...a: unknown[]) => (window as any).__chunk(...a), b, e, sampleRate, startFrame, len, maxPolyphony, preFrames, preCycle, Math.max(0, b - prerollSeconds * cps), m.ringingOnsets, [...new Set(est.used.filter(([c]) => c < b).map(([, o]) => o))]);
              const bytes = await lane.fetchBytes(page, rr.bytes);
              try { heapMb = (await page.metrics()).JSHeapUsedSize! / 1048576; } catch { /* page gone */ }
              return { r: rr, raw: bytes };
            }), v => [...(v.r.logs || []), ...(v.r.errs || [])]);
            const f = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
            // tail-truncation check: peak over the last 0.25 s of this chunk's tail margin (skip the last chunk: file ends there); measured on the context before trimming
            // (skipped for a chunk where a voice of the context still legitimately sounds in that window: its end is checked by the chunk that holds it)
            if (ci < wins.length - 1 && m.tailCheck) for (let i = Math.max(0, len - Math.round(TAIL_CHECK_S * sampleRate)); i < len; i++) { const pk = Math.max(Math.abs(f[i]), Math.abs(f[len + i])); if (pk > tailEndPeak) { tailEndPeak = pk; tailEndChunk = ci + 1; } }
            overlapAdd(L, R, trimChunk(f, len, preFrames, keep), startFrame);
            onsets += r.onsets; chunkLogs[ci] = r.logs; chunkErrs[ci] = r.errs; chunks++;
            console.log(`  chunk ${ci + 1}/${wins.length} cycles [${b.toFixed(2)}, ${e.toFixed(2)}) ${r.onsets} onsets, ctx ${len} frames, js heap ${heapMb.toFixed(0)} MB (${((Date.now() - t0) / 1000).toFixed(1)} s elapsed)`);
            await lane.quickClose(page);
          }
        } catch (err) {
          failure ??= err; aborted = true;
          for (const l of all) l.kill();
        } finally { await lane.close(); slot?.(); } // the slot is held as long as this lane has a browser
      };
      const others = await Promise.all(warming);
      const all = [main0, ...others.map(o => o.lane)];
      const held = planSlot; planSlot = null;
      await Promise.all([runLane(main0, held), ...others.map(o => runLane(o.lane, o.slot, o.page))]);
      if (failure !== null) throw failure;
      logs.push(...chunkLogs.flat()); errs.push(...chunkErrs.flat());
      wav = floatToWav16(L, R, sampleRate);
    }
    const info = analyzeWav(new Uint8Array(wav));
    const failures = sampleFailures(logs);
    const exp = expectedFrames(cycles, cps, sampleRate);
    console.log(`${onsets} onsets, ${chunks} render window(s), peak in last 0.25 s of tail margins ${tailEndPeak.toExponential(2)}`);
    console.log(`Output: ${info.frames} frames = ${info.seconds.toFixed(3)} s @ ${info.sampleRate} Hz x${info.channels} (${info.bitsPerSample}-bit fmt ${info.format}), rms ${info.rms.toFixed(5)}, peak ${info.peak.toFixed(3)}; expected ${exp} frames`);
    if (errs.length) console.log(`first trigger errors:\n  ${errs.slice(0, 2).join('\n  ')}`);
    console.log(`Sample/trigger failures: ${failures.length}${failures.length ? '\n  ' + failures.join('\n  ') : ''}`);
    console.log('No leading-silence trim: bar 0 is t=0 (offline render has no capture start-up latency).');
    const chk = checkRender(info, { sampleRate, expectedFrames: exp, failures, allowFailures });
    if (tailEndPeak > 1e-3) { chk.problems.push(`tail margin ${tailSeconds} s past a voice's end truncates ringing audio (peak ${tailEndPeak.toExponential(2)} at the end of chunk ${tailEndChunk}'s context) — raise --tail-seconds`); chk.ok = false; }
    if (onsets !== expectedOnsets) { chk.problems.push(`triggered ${onsets} onsets but the pattern has ${expectedOnsets} in range (chunk boundary loss?)`); chk.ok = false; }
    if (onsets === 0) { chk.problems.push('pattern has 0 onsets in range'); chk.ok = false; }
    if (sampleCache) console.log(`Sample cache: ${sampleCache.stats.requests} requests: ${sampleCache.stats.cache} from cache, ${sampleCache.stats.revalidated} revalidated (304), ${sampleCache.stats.network} fetched, ${sampleCache.stats.stale} stale-if-error`);
    console.log(`Wall time: ${((Date.now() - t0) / 1000).toFixed(1)} s for ${duration} s of audio`);
    // temp file beside the target, renamed only if every check passed; a failed render leaves NO file
    if (!commitOutput(outputPath, wav, () => chk.ok)) { console.error(`ERROR: offline render failed checks: ${chk.problems.join('; ')}; no output written`); exit = 1; }
    else console.log('OK');
  } catch (e: any) {
    console.error(`ERROR: ${e.message}`); exit = 1;
  } finally {
    planSlot?.();
    await stopWarming();
    // close all browsers (grace 5 s each, then SIGKILL the Chromium process: it is only ever OUR headless
    // Chromium, never an ffmpeg capture), stop the server, then exit explicitly so no handle can keep node alive.
    const killed = await closeAllWithin(launched.map(b => ({ close: () => b.close(), kill: () => b.process()?.kill('SIGKILL') })), 5000);
    if (killed) console.log(`[CLEANUP] ${killed} browser(s) did not close within 5 s and were killed`);
    server.close();
  }
  process.exit(exit);
}
main();
