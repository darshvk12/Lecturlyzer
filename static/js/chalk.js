// Chalk. Every letter is a set of pen strokes, so text can be written out the way a lecturer writes it.
import { calm } from './lib.js';

// Units: baseline 0, lowercase 10 high, capitals 15, tails down to -6. "-" marks straight strokes; the rest are curves.
const GLYPHS = {
  a: [9.2, '7.2 9,4.5 10,1.5 8.3,.4 4.6,1.6 .9,4 .1,6.3 2.4,7.3 6.5,7.4 9.6,7.2 4,7.9 .8,9.2 .4'], b: [7.8, '-.7 16,.5 0', '.5 5,2.5 9,5 9.8,7.3 7.6,7.4 3.5,5.2 .3,2.5 .2,.6 2.5'],
  c: [7, '7 8,5 10,2 9,.4 5,1.6 1,4.2 0,7 1.6'], d: [8, '7.1 8.4,4.6 9.9,1.6 8.4,.4 4.6,1.6 .9,4 .1,6.4 2.4,7.3 7', '-7.6 16,7.3 5,7.7 .2'], e: [7.3, '.7 5,4 5.3,7 6.2,6.6 8.8,4.4 10,1.8 8.8,.4 5,1.6 1.2,4.2 0,7.2 1.6'],
  f: [5.4, '6.2 14.8,4.6 16,2.8 14.4,2.5 9,2.4 0', '-0 9,5.4 9.4'], g: [7.8, '7.2 8.6,4.6 10,1.6 8.6,.4 5,1.6 1.4,4 .8,6.4 3,7.3 7,7.4 9.6,7.3 2,6.6 -4,4 -6,.8 -4.6'], h: [7.2, '-.7 16,.5 0', '.6 5,2.6 8.8,5 9.8,6.7 8,6.8 4,6.9 0'],
  i: [1.6, '-.8 9.6,.8 .2', '-.8 13.3,1 13.6'], j: [3, '2.4 9.6,2.4 0,2 -4.4,.3 -6,-1.3 -5', '-2.5 13.3,2.7 13.6'], k: [6.6, '-.7 16,.5 0', '-6 9.4,.7 4.2', '-2.6 6,6.6 0'], l: [2.4, '.8 16,.7 9,.7 3,1.2 .7,2.6 .2'],
  m: [10.8, '-.5 9.8,.5 0', '.6 5,2.2 9,4 9.8,5.2 8,5.3 4,5.3 0', '5.3 5,7 9,8.9 9.8,10.2 8,10.4 4,10.5 0'], n: [7.1, '-.5 9.8,.5 0', '.6 5,2.6 8.9,5 9.8,6.6 8,6.8 4,6.9 0'], o: [8, '4.4 10,1.5 8.8,.4 5,1.6 1,4.2 0,6.9 1.4,7.8 5.2,6.6 8.8,3.8 10'],
  p: [7.7, '-.6 9.8,.5 -6', '.6 5,2.5 9,5 9.8,7.3 7.6,7.4 3.5,5.2 .3,2.5 .3,.6 2.5'], q: [8, '7.2 8.6,4.6 10,1.6 8.6,.4 4.8,1.6 1,4 .2,6.4 2.6,7.3 7', '-7.4 9.7,7.3 -6,8.8 -4.6'], r: [5.4, '-.6 9.8,.6 0', '.7 5,2.2 8.6,4 9.8,5.8 9.2'],
  s: [6.3, '6 8.6,4 10,1.4 9.2,1 7,3.4 5.4,6 3.8,6 1.4,3.6 0,.4 1.2'], t: [5.6, '2.6 14,2.5 8,2.5 3.5,3 1,4.5 .1,6 .8', '-0 9.6,5.6 9.9'], u: [7.2, '.5 9.8,.5 3.5,1.8 .5,4 .2,6 2.4,6.8 6', '-6.9 9.8,6.9 .2'],
  v: [7, '-.2 9.8,3.6 .2,7 9.8'], w: [10.4, '-.2 9.8,2.6 .2,5.2 8,7.8 .2,10.4 9.8'], x: [6.7, '-.4 9.8,6.6 .2', '-6.4 9.8,.2 .2'], y: [7.2, '-.2 9.8,3.7 1.4', '7.2 9.8,4 .8,1.8 -4.6,-.4 -6'], z: [7, '-.6 9.6,6.6 9.8,.4 .3,7 .3'],
  A: [10, '-0 0,5 15,10 0', '-1.8 5,8.2 5.2'], B: [8.6, '-.6 15,.6 0', '.6 15,5.5 14.6,7.4 11.6,5.4 8.4,.8 7.8,6 7.4,8.4 4,6 .6,.6 0'], C: [9.4, '9 12.6,6.4 15,2.6 13.4,.4 7.6,2.2 1.8,6 0,9.4 2'], D: [9.2, '-.6 15,.6 0', '.4 15,5.5 14,9 8,6 1.6,.4 0'],
  E: [7.6, '-7.4 15,.6 15,.6 0,7.6 .1', '-.6 7.8,6.2 8'], F: [7.2, '-7.4 15,.6 15,.6 0', '-.6 7.8,6 8'], G: [10, '9 12.6,6.4 15,2.6 13.4,.4 7.6,2.2 1.6,6 0,9 2,9.2 6.6', '-5.6 6.8,10 6.8'], H: [9.2, '-.6 15,.6 0', '-8.8 15,8.8 0', '-.6 7.6,8.8 7.8'],
  I: [1.6, '-.8 15,.8 0'], J: [6.4, '6 15,6 9,6 4,4.6 .6,2.4 0,.2 2'], K: [8.6, '-.6 15,.6 0', '-8 15,.8 6.6', '-3 8.8,8.6 0'], L: [7.2, '-.6 15,.6 0,7.2 .1'], M: [12, '-.4 0,1.2 15,6 4,10.8 15,12 0'], N: [9.2, '-.6 0,.8 15,8.8 0,9 15'],
  O: [11.2, '5.8 15,2 13.4,.4 7.5,2 1.6,5.6 0,9.4 1.8,11 7.5,9.4 13.4,5.2 15'], P: [8, '-.6 15,.6 0', '.6 15,6 14.6,8 11.2,6 7.6,.7 7'], Q: [11.2, '5.8 15,2 13.4,.4 7.5,2 1.6,5.6 0,9.4 1.8,11 7.5,9.4 13.4,5.2 15', '-7 4,11 -1'], R: [8.6, '-.6 15,.6 0', '.6 15,6 14.6,8 11.2,6 7.6,.7 7', '-4 7.2,8.6 0'],
  S: [8.6, '8 12.8,5 15,1.6 13.8,1.2 10.4,4.8 7.8,8.4 5,7.8 1.4,4.2 0,.4 2'], T: [10, '-0 15,10 15', '-5 15,5 0'], U: [9.6, '.6 15,.6 5,2.2 .9,5 0,7.8 1,9.2 5,9.2 15'], V: [10, '-0 15,5 0,10 15'], W: [14, '-0 15,3.4 0,7 12,10.6 0,14 15'], X: [9, '-.4 15,8.8 0', '-8.6 15,.2 0'], Y: [9.2, '-0 15,4.6 7.6,9.2 15', '-4.6 7.6,4.6 0'], Z: [9, '-.4 15,8.8 15,.2 .2,9 .2'],
  0: [8.6, '4.6 15,1.6 13,.5 7.5,1.6 2,4.4 0,7.2 2,8.2 7.5,7.2 13,4.2 15'], 1: [3.6, '-0 12,2.8 15,2.8 0'], 2: [8, '.6 12,2.6 14.8,5.6 14.6,7.2 11.6,5.4 7.4,.4 .2', '-.4 .2,8 .3'], 3: [7.8, '.8 13.4,3.8 15,6.8 13,6.2 9.4,3 8,6.8 6.6,7.4 3,4.6 0,.4 1.4'], 4: [8.6, '-5.6 15,.4 4.6,8.6 4.8', '-6 9,6 0'],
  5: [7.8, '-7.2 15,1.6 15,1 8.4', '1 8.4,4.4 9.4,7.2 7,7.2 2.8,4.2 0,.4 1.4'], 6: [8, '6.4 14.6,2.8 11,.6 5,2 .8,4.6 0,7.4 2.4,6.8 6.8,4 8,1 5'], 7: [7.6, '-.2 15,7.6 15,2.6 0'], 8: [8, '4.2 8,1.2 10.6,2 14,4.4 15,6.8 13.6,6.4 10.6,2 6.4,.6 3,2.4 .3,5 .1,7.4 2.4,6.6 6,4.2 8'], 9: [8, '7.2 10.4,4 7,1 9,1.4 13.4,4.4 15,7 13,7.2 8,5 0'],
  '.': [1.6, '-.7 .2,1 .5'], ',': [1.8, '1.2 1,1.1 -.8,.1 -2.8'], '?': [7, '.4 12,2.6 15,5.8 14.2,6.4 11,3.6 7.8,3.4 4.4', '-3.4 .3,3.7 .6'], '!': [1.8, '-1 15,.9 4.6', '-.8 .3,1.1 .6'], "'": [1.6, '-1 15.6,.7 12.4'], '"': [4, '-.8 15.6,.6 12.4', '-3.4 15.6,3.2 12.4'], '-': [5.4, '-.4 5.4,5 5.6'], ':': [1.8, '-.8 7.6,1.1 7.9', '-.8 .4,1.1 .7'], ';': [1.8, '-.8 7.6,1.1 7.9', '1.2 1,1.1 -.8,.1 -2.8'],
  '(': [3.4, '3.2 16,.8 11,.8 3,3.2 -2'], ')': [3.4, '.2 16,2.6 11,2.6 3,.2 -2'], '/': [6, '-6 16,0 -2'], '%': [10, '-9 15,1 0', '2.6 15,.6 12.8,2.4 10.6,4.4 12.8,2.4 15', '7.8 4.6,5.8 2.4,7.6 .2,9.6 2.4,7.6 4.6'], '&': [9.4, '9 0,2.4 10.4,3.4 14.6,6 13.6,5.2 9.4,.8 4.6,2.4 .4,6 .8,8.8 6'], '+': [7, '-3.5 9.4,3.5 2', '-0 5.7,7 5.8'], '=': [7, '-.2 7.4,6.8 7.6', '-.2 3.8,6.8 4'], '_': [22, '-0 -1,22 -.8'], '×': [6, '-.4 8.6,5.4 2.4', '-5.4 8.6,.4 2.4'], '…': [8, '-.7 .2,1 .5', '-3.7 .2,4 .5', '-6.7 .2,7 .5'],
};
const SAME = { '’': "'", '‘': "'", '“': '"', '”': '"', '–': '-', '—': '-' };
const curve = (pts, n = 6) => pts.flatMap((p, i) => {
  if (i === pts.length - 1) return [p];
  const a = pts[Math.max(0, i - 1)], b = pts[i + 1], c = pts[Math.min(pts.length - 1, i + 2)];
  return Array.from({ length: n }, (_, k) => { const t = k / n, f = d => .5 * (2 * p[d] + (b[d] - a[d]) * t + (2 * a[d] - 5 * p[d] + 4 * b[d] - c[d]) * t * t + (3 * p[d] - a[d] - 3 * b[d] + c[d]) * t ** 3); return [f(0), f(1)]; });
});
const long = s => s.reduce((n, p, i) => i ? n + Math.hypot(p[0] - s[i - 1][0], p[1] - s[i - 1][1]) : 0, 0);
const ready = {};
for (const [ch, [w, ...strokes]] of Object.entries(GLYPHS)) {
  const lines = strokes.map(s => { const flat = s[0] === '-', pts = (flat ? s.slice(1) : s).split(',').map(p => p.split(' ').map(Number)); return flat ? pts : curve(pts); });
  ready[ch] = { w, lines, sizes: lines.map(long) };
}
const plain = new Map();
function spell(word) { // the letters to draw, or null when the script isn't one the chalk knows
  if (!plain.has(word)) { const out = [...word.normalize('NFD').replace(/\p{M}/gu, '')].map(c => ready[SAME[c] ?? c]); plain.set(word, out.every(Boolean) ? out : null); }
  return plain.get(word);
}
const GAP = 2.5, SPACE = 6.2, other = size => `600 ${size * .8}px "Segoe Print", "Noteworthy", cursive`;
let ruler;
export function measure(word, size) {
  const letters = spell(word);
  if (letters) return letters.reduce((n, g) => n + g.w + GAP, -GAP) * size / 22;
  ruler ??= document.createElement('canvas').getContext('2d');
  ruler.font = other(size);
  return ruler.measureText(word).width;
}
export const space = size => SPACE * size / 22;
// Words into lines: [{ text, x, y, size }]. y is the baseline, and `height` is where the last line ends.
export function layout(text, size, width, { lead = 1.3, align = 'left' } = {}) {
  const out = [], rows = [[]];
  let x = 0;
  for (const word of text.split(/\s+/).filter(Boolean)) {
    const w = measure(word, size);
    if (x && x + w > width) { rows.push([]); x = 0; }
    rows.at(-1).push({ text: word, x, w, size });
    x += w + space(size);
  }
  rows.forEach((row, i) => { const end = row.at(-1), push = align === 'center' && end ? (width - end.x - end.w) / 2 : 0; for (const w of row) out.push({ ...w, x: w.x + push, y: size * (.82 + i * lead) }); });
  return { words: out, height: size * (rows.length - 1) * lead + size * 1.16, rows: rows.length };
}

export function seeded(n) { return () => { n = n + 0x6D2B79F5 | 0; let t = Math.imul(n ^ n >>> 15, 1 | n); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
export const hash = s => [...`${s}`].reduce((n, c) => (n * 31 + c.charCodeAt(0)) >>> 0, 7);

// The tooth of the board: chalk only catches on the high spots.
const sticks = new Map();
function stick(ctx, color) {
  if (!sticks.has(color)) {
    const c = document.createElement('canvas'), n = 256, r = seeded(5);
    c.width = c.height = n;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.fillStyle = color; g.fillRect(0, 0, n, n);
    const d = g.getImageData(0, 0, n, n);
    for (let i = 3; i < d.data.length; i += 4) { const v = r(); d.data[i] = v < .13 ? 50 : v < .34 ? 165 : 246; }
    g.putImageData(d, 0, 0);
    sticks.set(color, ctx.createPattern(c, 'repeat'));
  }
  return sticks.get(color);
}
let trace = null; // while a board is being prepared, every stroke is noted here so it can be drawn again at writing speed
function rub(ctx, lines, width, color) {
  trace?.push(...lines.map(pts => ({ pts, width })));
  const path = new Path2D();
  for (const l of lines) { path.moveTo(l[0][0], l[0][1]); for (const p of l.slice(1)) path.lineTo(p[0], p[1]); }
  ctx.save();
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.strokeStyle = stick(ctx, color);
  ctx.globalAlpha *= .125; ctx.lineWidth = width * 1.6; ctx.stroke(path);
  ctx.globalAlpha *= 8; ctx.lineWidth = width; ctx.stroke(path);
  ctx.restore();
}
// Draws one word, up to `part` of the way through. Returns where the chalk is, if it is still writing.
export function write(ctx, { text, x, y, size }, color = '#f6f5ec', part = 1, weight = 1) {
  const letters = spell(text), u = size / 22, r = seeded(hash(text) + Math.round(x * 3 + y * 7));
  if (!letters) { trace?.push({ pts: [[x, y - size * .35], [x + measure(text, size), y - size * .35]], width: size }); ctx.save(); ctx.font = other(size); ctx.fillStyle = stick(ctx, color); ctx.globalAlpha *= part; ctx.fillText(text, x, y); ctx.restore(); return null; }
  let left = part >= 1 ? Infinity : part * letters.reduce((n, g) => n + g.sizes.reduce((a, b) => a + b, 0), 0), at = 0, tip = null;
  const lines = [];
  for (const g of letters) {
    const lean = (r() - .5) * .07, lift = (r() - .5) * .9, big = .97 + r() * .07;
    g.lines.forEach((line, i) => {
      if (left <= 0) return;
      const out = [];
      let used = 0;
      for (let k = 0; k < line.length; k++) {
        if (k) { used += Math.hypot(line[k][0] - line[k - 1][0], line[k][1] - line[k - 1][1]); if (used > left && out.length > 1) break; }
        const px = line[k][0] * big, py = line[k][1] * big;
        out.push([x + (at + px + py * (lean + .05)) * u, y - (py + lift - px * lean) * u]);
      }
      left -= g.sizes[i];
      if (left < 0) tip = out.at(-1);
      lines.push(out);
    });
    at += g.w + GAP;
  }
  rub(ctx, lines, Math.max(1.5, 1.72 * u * weight), color);
  return tip;
}
export function say(ctx, text, x, y, size, color, { width = 1e5, align, lead, weight } = {}) {
  const l = layout(text, size, width, { align, lead });
  for (const w of l.words) write(ctx, { ...w, x: x + w.x, y: y + w.y }, color, 1, weight);
  return l.height;
}
// A freehand line through some points, straight or curved, with a little wobble.
export function line(ctx, pts, color = '#f6f5ec', width = 3, { bend = false, seed = 1, wobble = 1 } = {}) {
  const r = seeded(seed + Math.round(pts[0][0]));
  const loose = bend ? pts : pts.flatMap((p, i) => { if (!i) return [p]; const a = pts[i - 1], n = Math.max(1, Math.round(Math.hypot(p[0] - a[0], p[1] - a[1]) / 60)); return Array.from({ length: n }, (_, k) => { const t = (k + 1) / n, w = t < 1 ? (r() - .5) * 3 * wobble : 0; return [a[0] + (p[0] - a[0]) * t + w, a[1] + (p[1] - a[1]) * t + w]; }); });
  rub(ctx, [bend ? curve(loose, 8) : loose], width, color);
}
export const loop = (ctx, x, y, rx, ry, color, width = 3, seed = 1) => line(ctx, Array.from({ length: 15 }, (_, i) => { const a = -2 + i / 13.2 * Math.PI * 2, k = 1 + Math.sin(i * 2.1 + seed) * .025 + i * .003; return [x + Math.cos(a) * rx * k, y + Math.sin(a) * ry * k]; }), color, width, { bend: true });
export const box = (ctx, x, y, w, h, color, width = 3) => line(ctx, [[x, y], [x + w, y + 2], [x + w - 1, y + h], [x + 1, y + h - 1], [x, y - 2]], color, width);
export function arrow(ctx, pts, color, width = 3) {
  line(ctx, pts, color, width, { bend: pts.length > 2 });
  const [a, b] = pts.slice(-2), t = Math.atan2(b[1] - a[1], b[0] - a[0]), s = width * 4.6;
  line(ctx, [[b[0] - Math.cos(t - .5) * s, b[1] - Math.sin(t - .5) * s], b, [b[0] - Math.cos(t + .5) * s, b[1] - Math.sin(t + .5) * s]], color, width, { wobble: 0 });
}

/* ---------- boards ---------- */
// Chalk colours, and the same hues dark enough to read on paper.
export const TINTS = ['#ffe27a', '#9bdcff', '#ffb3bd', '#bdf0a8', '#ffc48a', '#dccbff'];
export const INKS = ['#7d5a00', '#0a5f8c', '#ad2443', '#2b7221', '#9c4700', '#6541ad'];
export const CHALK = '#f6f5ec';
export const W = 1024, H = 512; // one wide board, in its own units
const picture = src => { const i = new Image(); i.src = src; return i.decode().then(() => i); };
export let slateImage = null;
export const slateReady = picture('/static/img/slate.webp').then(i => slateImage = i).catch(() => null);
export function clean(ctx, w, h) {
  ctx.fillStyle = '#25493d'; ctx.fillRect(0, 0, w, h);
  if (slateImage) ctx.drawImage(slateImage, 0, 0, w, h);
}
// The eraser. It works across the board in sweeps, and leaves the ghost of what was there.
export function wipe(ctx, w, h, amount) {
  if (amount <= .01) return;
  const c = document.createElement('canvas');
  c.width = ctx.canvas.width; c.height = ctx.canvas.height;
  const g = c.getContext('2d'), m = ctx.getTransform(), rows = 4, tall = h / rows, pts = [];
  for (let i = 0; i < rows; i++) for (let k = 0; k <= 12; k++) { const t = i % 2 ? 1 - k / 12 : k / 12; pts.push([t * w, tall * (rows - i - .5) + Math.sin(k / 12 * Math.PI) * tall * .22 - tall * .1]); }
  const upto = amount * (pts.length - 1), cut = pts.slice(0, Math.floor(upto) + 1), next = pts[Math.floor(upto) + 1], a = cut.at(-1);
  if (next) cut.push([a[0] + (next[0] - a[0]) * (upto % 1), a[1] + (next[1] - a[1]) * (upto % 1)]);
  g.setTransform(m);
  g.lineWidth = tall * 1.16; g.lineJoin = 'round'; g.lineCap = 'butt';
  g.beginPath(); cut.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.stroke();
  g.globalCompositeOperation = 'source-in';
  clean(g, w, h);
  ctx.save();
  ctx.globalAlpha = .87; ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(c, 0, 0);
  ctx.setTransform(m);
  ctx.globalAlpha = .05; ctx.strokeStyle = '#fff';
  for (const d of [-.5, -.2, .14, .46]) { ctx.lineWidth = tall * .07; ctx.beginPath(); cut.forEach((p, i) => i ? ctx.lineTo(p[0], p[1] + d * tall) : ctx.moveTo(p[0], p[1] + d * tall)); ctx.stroke(); }
  ctx.restore();
  return cut.at(-1);
}
// Writes a finished picture out by hand: each stroke uncovers the part of the picture beneath it.
// `k` is pixels per unit. With `stick`, a piece of chalk follows the writing. Returns a way to stop.
function reveal(ctx, k, done, strokes, time, stick) {
  const all = strokes.map(({ pts, width }) => { const at = [0]; for (let i = 1; i < pts.length; i++) at.push(at[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])); return { pts, width, at, size: at.at(-1) + 9 }; });
  const total = all.reduce((n, s) => n + s.size, 0), ink = ctx.createPattern(done, 'no-repeat'), canvas = ctx.canvas;
  let n = 0, used = 0, from = 0, start = 0, frame = 0, chalk = null, over = false;
  if (stick && canvas.parentElement) { chalk = document.createElement('i'); chalk.className = 'stick'; canvas.parentElement.append(chalk); }
  const end = () => { if (over) return; over = true; cancelAnimationFrame(frame); clearTimeout(late); chalk?.remove(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.drawImage(done, 0, 0); };
  const step = now => {
    start ||= now;
    const goal = now - start >= time ? Infinity : (now - start) / time * total;
    let tip = null;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.strokeStyle = ink; ctx.lineCap = ctx.lineJoin = 'round';
    while (n < all.length && used < goal) {
      const s = all[n], to = Math.min(s.at.at(-1), goal - used), point = d => { let i = 1; while (i < s.at.length - 1 && s.at[i] < d) i++; const a = s.pts[i - 1], b = s.pts[i] || a, t = s.pts[i] ? Math.min(1, (d - s.at[i - 1]) / (s.at[i] - s.at[i - 1] || 1)) : 0; return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]; };
      const path = [point(from), ...s.pts.filter((_, i) => s.at[i] > from && s.at[i] < to), tip = point(to)];
      ctx.lineWidth = (s.width * 1.6 + 3) * k;
      ctx.beginPath(); path.forEach((p, i) => i ? ctx.lineTo(p[0] * k, p[1] * k) : ctx.moveTo(p[0] * k, p[1] * k)); ctx.stroke();
      if (goal - used >= s.size) { used += s.size; n++; from = 0; } else { from = to; break; }
    }
    if (chalk && tip) { const f = canvas.clientWidth / canvas.width * k; chalk.style.transform = `translate(${canvas.offsetLeft + tip[0] * f}px, ${canvas.offsetTop + tip[1] * f}px) rotate(-38deg)`; }
    if (n < all.length) frame = requestAnimationFrame(step); else end();
  };
  const late = setTimeout(end, time + 900); // a tab in the background doesn't get frames
  frame = requestAnimationFrame(step);
  return end;
}
const noted = paint => { trace = []; try { paint(); return trace; } finally { trace = null; } };

// Paints once the canvas is near the screen, and again if its size changes. With `time`, it is written out as it comes into view.
export function board(canvas, w, h, paint, { time = 0, stick = false } = {}) {
  canvas.style.aspectRatio = `${w} / ${h}`;
  let waiting = time > 0 && !calm(), stop = null;
  const draw = async () => {
    await slateReady;
    const wide = canvas.clientWidth, dpr = Math.min(devicePixelRatio || 1, 2);
    if (!wide) return;
    const k = Math.round(wide * dpr) / w;
    if (canvas.width === Math.round(w * k) && canvas.done) return;
    stop?.(); stop = null;
    canvas.width = Math.round(w * k); canvas.height = Math.round(h * k); canvas.done = true;
    const ctx = canvas.getContext('2d');
    ctx.scale(k, k);
    clean(ctx, w, h);
    if (!waiting) { paint(ctx, w, h); return; }
    new IntersectionObserver((e, self) => {
      if (!e.some(x => x.isIntersecting)) return;
      self.disconnect();
      if (!waiting || !canvas.width) return;
      waiting = false;
      const done = document.createElement('canvas'), d = (done.width = canvas.width, done.height = canvas.height, done.getContext('2d')), scale = canvas.width / w;
      d.scale(scale, scale);
      clean(d, w, h);
      stop = reveal(ctx, scale, done, noted(() => paint(d, w, h)), time, stick);
    }, { threshold: .4 }).observe(canvas);
  };
  new IntersectionObserver((e, self) => { if (e.some(x => x.isIntersecting)) { self.disconnect(); draw(); new ResizeObserver(draw).observe(canvas); } }, { rootMargin: '400px' }).observe(canvas);
  canvas.redraw = () => { waiting = false; canvas.done = false; draw(); };
  return canvas;
}
// A lecture is a board with its title and its terms. What you are forgetting has been wiped.
export function lectureBoard(canvas, lecture, how) {
  return board(canvas, 640, 400, (ctx, w, h) => {
    const n = hash(lecture.id), tint = TINTS[n % TINTS.length], r = seeded(n);
    let size = 54, l;
    do { size -= 4; l = layout(lecture.title, size, w - 76, { lead: 1.14 }); } while (l.rows > (size > 30 ? 2 : 4));
    for (const p of l.words) write(ctx, { ...p, x: p.x + 38, y: p.y + 30 }, CHALK, 1, 1.1);
    const under = 30 + l.height + 2;
    line(ctx, [[38, under], [38 + Math.min(w - 80, Math.max(...l.words.map(p => p.x + p.w))), under - 4]], tint, 4);
    const terms = (lecture.terms || []).slice(0, 4), spots = terms.length > 3 ? [[.25, .1], [.72, .22], [.24, .78], [.73, .86]] : terms.length > 2 ? [[.25, .18], [.72, .36], [.34, .86]] : [[.28, .3], [.7, .72]], top = under + 34, room = h - top - 42;
    const at = terms.map((t, i) => { let s = 32; while (measure(t, s) > w * .36 && s > 15) s -= 2; return { t, s, x: 20 + spots[i][0] * (w - 40), y: top + spots[i][1] * room, w: t.split(' ').reduce((a, b) => a + measure(b, s) + space(s), -space(s)) }; });
    at.forEach((p, i) => { if (i) { const o = at[i - 1], d = Math.atan2(p.y - o.y, p.x - o.x); arrow(ctx, [[o.x + Math.cos(d) * (o.w / 2 + 26), o.y + Math.sin(d) * 34], [p.x - Math.cos(d) * (p.w / 2 + 32), p.y - Math.sin(d) * 40]], '#cfdcd4', 2.6); } });
    at.forEach((p, i) => { const c = i ? CHALK : tint; say(ctx, p.t, p.x - p.w / 2, p.y - p.s * .55, p.s, c); if (i % 2 === 0) loop(ctx, p.x, p.y, p.w / 2 + 22, p.s * .95, tint, 3, r() * 9); });
    wipe(ctx, w, h, lecture.cards ? .92 * lecture.due / lecture.cards : 0);
  }, how);
}

/* ---------- headings written in chalk ---------- */
// The words stay in the page for reading and searching; the canvas shows them as handwriting.
export function chalk(el, { slow = true } = {}) {
  const text = el.textContent.trim().replace(/\s+/g, ' '), canvas = document.createElement('canvas'), words = document.createElement('span');
  words.className = 'sr'; words.textContent = text;
  canvas.setAttribute('aria-hidden', 'true');
  el.replaceChildren(words, canvas);
  el.classList.add('chalked');
  let waiting = slow && !calm(), wide = 0, stop = null;
  const draw = () => {
    const style = getComputedStyle(el), size = parseFloat(style.fontSize), w = el.clientWidth, dpr = Math.min(devicePixelRatio || 1, 2);
    if (!w) return;
    stop?.(); stop = null;
    const l = layout(text, size, w - size * .2, { lead: 1.12, align: style.textAlign });
    canvas.width = w * dpr; canvas.height = l.height * dpr; canvas.style.height = `${l.height}px`;
    const paint = ctx => { ctx.scale(dpr, dpr); for (const p of l.words) write(ctx, { ...p, x: p.x + size * .08 }, style.color, 1, 1.08); };
    if (!waiting) { paint(canvas.getContext('2d')); return; }
    return () => {
      const done = document.createElement('canvas');
      done.width = canvas.width; done.height = canvas.height;
      const strokes = noted(() => paint(done.getContext('2d')));
      stop = reveal(canvas.getContext('2d'), dpr, done, strokes, 350 + text.length * 26, size > 40);
    };
  };
  let begin = null;
  new ResizeObserver(() => { if (el.clientWidth !== wide) { wide = el.clientWidth; begin = draw(); } }).observe(el);
  if (waiting) new IntersectionObserver((e, self) => {
    if (!e.some(x => x.isIntersecting)) return;
    self.disconnect();
    begin ??= draw();
    waiting = false;
    begin?.();
  }, { threshold: .3 }).observe(el);
  return el;
}
