// The parallel renderer against the sequential one (MIDIGREP_RENDER_PARALLEL=0) on the same windows: reverb, delay,
// ducking, a cut group and an LFO over several chunk boundaries. Skipped without a build or Chromium.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const RENDERER = fileURLToPath(new URL('../dist/render-strudel-offline.js', import.meta.url));
let haveChromium = false;
try { const p = (await import('puppeteer')).default; haveChromium = fs.existsSync(p.executablePath()); } catch { /* no puppeteer */ }
const skip = !fs.existsSync(RENDERER) || !haveChromium ? 'renderer build or Chromium missing' : false;

const CODE = `setcps(0.5)
$: stack(
  note("c2 e2 g2 b2").s("sawtooth").lpf(800).orbit(2).gain(0.3),
  note("c1 ~ c1 ~").s("sine").duckorbit(2).duckdepth(0.7).gain(0.5),
  note("c5 g5 e5 c6 g5 e5").s("triangle").room(0.4).delay(0.3).gain(0.25),
  s("white*8").hpf(6000).lpf(sine.range(7000, 12000).slow(3)).release(0.05).cut(1).gain(0.15)
)`;

async function render(env) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'offline-par-'));
  const src = path.join(dir, 'p.strudel'), out = path.join(dir, 'o.wav');
  fs.writeFileSync(src, CODE);
  const p = spawn('nice', ['node', RENDERER, src, '-o', out, '-d', '12', '--chunk-seconds', '2', '--tail-seconds', '3'],
    { env: { ...process.env, MIDIGREP_RENDER_SLOT_DIR: path.join(dir, 'slots'), ...env } });
  let log = ''; p.stdout.on('data', d => log += d); p.stderr.on('data', d => log += d);
  const status = await new Promise(r => p.on('close', r));
  assert.equal(status, 0, log);
  return { log, wav: fs.readFileSync(out), slots: path.join(dir, 'slots') };
}

test('parallel lanes give the sequential render within 1 LSB and leave no slot behind', { skip }, async () => {
  const seq = await render({ MIDIGREP_RENDER_PARALLEL: '0' });
  const par = await render({ MIDIGREP_RENDER_WORKERS: '3' });
  assert.match(seq.log, /sequential/);
  assert.match(par.log, /up to 3 lanes/);
  assert.equal(par.wav.length, seq.wav.length);
  let max = 0;
  for (let i = 44; i < seq.wav.length; i += 2) max = Math.max(max, Math.abs(seq.wav.readInt16LE(i) - par.wav.readInt16LE(i)));
  assert.ok(max <= 1, `max sample difference ${max} LSB`);
  assert.deepEqual(fs.readdirSync(par.slots), []);
});
