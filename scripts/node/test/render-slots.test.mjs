import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { spawnSync } from 'node:child_process';
import { slotCount, parallelOn, tryAcquire, acquire } from '../dist/render-slots.js';

const GB = 1024 ** 3;
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'slots-'));

test('the lane budget follows cores and memory; the override wins and a bad one is an error', () => {
  assert.equal(slotCount({}, 12, 32 * GB), 8);   // memory bound
  assert.equal(slotCount({}, 8, 64 * GB), 6);    // core bound
  assert.equal(slotCount({}, 2, 4 * GB), 1);
  assert.equal(slotCount({ MIDIGREP_RENDER_WORKERS: '3' }, 12, 32 * GB), 3);
  for (const bad of ['0', '-1', 'x', '1.5']) assert.throws(() => slotCount({ MIDIGREP_RENDER_WORKERS: bad }, 12, 32 * GB), /positive integer/);
  assert.equal(parallelOn({}), true);
  assert.equal(parallelOn({ MIDIGREP_RENDER_PARALLEL: '0' }), false);
});

test('no more holders than slots; a release frees one', async () => {
  const dir = tmp();
  const a = tryAcquire(dir, 2), b = tryAcquire(dir, 2);
  assert.ok(a && b);
  assert.equal(tryAcquire(dir, 2), null);
  assert.equal(await acquire(dir, 2, () => true), null); // cancelled: no work left, stop waiting
  setTimeout(a, 50);
  const c = await acquire(dir, 2, () => false, 10);
  assert.ok(c);
  a(); // a second release of the same slot must not free its new owner
  assert.equal(tryAcquire(dir, 2), null);
  b(); c();
  assert.deepEqual(fs.readdirSync(dir), []);
});

test('the slot of a dead process is taken over', () => {
  const dir = tmp();
  const dead = spawnSync(process.execPath, ['-e', '']).pid;
  fs.writeFileSync(path.join(dir, 'slot-0'), String(dead));
  const r = tryAcquire(dir, 1);
  assert.ok(r);
  r();
});
