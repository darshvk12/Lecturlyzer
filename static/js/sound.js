// The recording's own loudness, for the strip under the player.
import { line, TINTS } from './chalk.js';

// Reads the server's spectrogram file: rate and band count, then one byte per cell.
export class Sound {
  constructor(buffer) {
    const [rate, bands] = new Float32Array(buffer, 0, 2);
    Object.assign(this, { rate, bands, cells: new Uint8Array(buffer, 8) });
    this.length = Math.floor(this.cells.length / bands);
    this.seconds = this.length / rate;
  }
  static async load(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('The sound of this lecture couldn’t be loaded.');
    return new Sound(await r.arrayBuffer());
  }
}
// One chalk stroke per moment: its height is how loud it was, its colour the chapter.
export function strip(sound, chapters, span, w, H, dpr = 1) {
  const c = document.createElement('canvas'), n = Math.min(420, Math.max(2, Math.floor(w / 5)));
  c.width = w * dpr; c.height = H * dpr;
  if (!sound?.length) return c;
  const ctx = c.getContext('2d'), raw = Array.from({ length: n }, (_, i) => {
    const from = Math.floor(i / n * sound.length), to = Math.max(from + 1, Math.floor((i + 1) / n * sound.length)), stride = Math.max(1, Math.floor((to - from) / 30));
    let sum = 0, count = 0;
    for (let t = from; t < to; t += stride) for (let k = 0; k < sound.bands; k += 2) { sum += sound.cells[t * sound.bands + k] || 0; count++; }
    return sum / count;
  });
  ctx.scale(dpr, dpr);
  const top = Math.max(1, ...raw);
  raw.forEach((v, i) => {
    const t = (i + .5) / n * span, k = Math.max(0, chapters.findLastIndex(x => t >= x.start)), size = Math.max(2, (v / top) ** 1.4 * (H - 6)), x = (i + .5) / n * w;
    line(ctx, [[x, H / 2 - size / 2], [x, H / 2 + size / 2]], TINTS[k % TINTS.length], Math.min(3.2, w / n * .62), { wobble: 0 });
  });
  return c;
}
