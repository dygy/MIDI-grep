/**
 * Machine-wide budget of render lanes (one lane = one headless Chromium rendering one chunk). A render runs its chunks in
 * several lanes at once, and the calibrator runs several renders at once: without a shared budget they would multiply.
 * A slot is a file holding its owner's pid, created with O_EXCL; a slot of a dead process is taken over. A lane holds its
 * slot for as long as it has a browser and never waits for another lane while holding one, so renders cannot deadlock
 * each other and the machine never runs more lane browsers than slots.
 */
import * as fs from 'fs';
import * as path from 'path';

/** Cores left to the node drivers and the compare / python stages that run beside the renders. */
const SPARE_CORES = 2;
/** RAM per lane the machine must have (total, not free: macOS reports almost nothing as free). */
const RAM_GB_PER_SLOT = 4;

export function slotCount(env: Record<string, string | undefined>, cpus: number, totalMemBytes: number): number {
  const raw = (env.MIDIGREP_RENDER_WORKERS ?? '').trim();
  if (raw) {
    const n = Number(raw);
    if (!Number.isInteger(n) || n < 1) throw new Error(`MIDIGREP_RENDER_WORKERS=${raw}: expected a positive integer`);
    return n;
  }
  return Math.max(1, Math.min(cpus - SPARE_CORES, Math.floor(totalMemBytes / 1024 ** 3 / RAM_GB_PER_SLOT)));
}

/** false = MIDIGREP_RENDER_PARALLEL=0: the sequential renderer (one lane, 20 s chunks, no slots). */
export function parallelOn(env: Record<string, string | undefined>): boolean {
  return (env.MIDIGREP_RENDER_PARALLEL ?? '1').trim() !== '0';
}

export const defaultSlotDir = () => `/tmp/midigrep-render-slots-${process.getuid?.() ?? 0}`;

const alive = (pid: number) => { try { process.kill(pid, 0); return true; } catch (e: any) { return e.code === 'EPERM'; } };

export type Release = () => void;

export function tryAcquire(dir: string, slots: number): Release | null {
  fs.mkdirSync(dir, { recursive: true });
  for (let i = 0; i < slots; i++) {
    const file = path.join(dir, `slot-${i}`);
    for (let k = 0; k < 2; k++) {
      try {
        fs.writeFileSync(file, String(process.pid), { flag: 'wx' });
        let held = true;
        const release = () => { if (!held) return; held = false; process.removeListener('exit', release); fs.rmSync(file, { force: true }); };
        process.on('exit', release);
        return release;
      } catch (e: any) {
        if (e.code !== 'EEXIST') throw e;
        let owner = 0;
        try { owner = Number(fs.readFileSync(file, 'utf8')); } catch { continue; } // released in between: try again
        if (!(owner > 0) || alive(owner)) break; // empty = being written right now
        fs.rmSync(file, { force: true });
      }
    }
  }
  return null;
}

/** Waits for a free slot; `cancelled` ends the wait (null) when there is no work left to do. */
export async function acquire(dir: string, slots: number, cancelled: () => boolean = () => false, pollMs = 100): Promise<Release | null> {
  for (;;) {
    if (cancelled()) return null;
    const r = tryAcquire(dir, slots);
    if (r) return r;
    await new Promise(res => setTimeout(res, pollMs));
  }
}
