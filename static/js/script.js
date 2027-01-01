// Plans what goes on each board, and writes it at the speed it was said.
import { CHALK, TINTS, clean, layout, line, measure, space, write, say, loop, slateReady, W, H } from './chalk.js';
import { calm } from './lib.js';

const SIZE = 45, LEAD = 1.42, LEFT = 52, ROOM = W - LEFT * 2, TOP = 92, ROWS = 6;
export class Script {
  constructor(lecture) {
    this.lecture = lecture;
    const marks = new Map(lecture.notes.terms.flatMap(t => t.at.map(at => [at, t.name.split(' ').length])));
    this.pages = [];
    lecture.notes.chapters.forEach((c, n) => {
      const tint = TINTS[n % TINTS.length];
      let page = null, x = 0, row = 0;
      const open = () => { page = { chapter: n, title: c.title, tint, first: !this.pages.length || this.pages.at(-1).chapter !== n, words: [] }; this.pages.push(page); x = row = 0; };
      open();
      for (const s of lecture.sentences.slice(c.first, c.last + 1)) {
        // A sentence that won't fit starts on a clean board, unless this one is still mostly empty.
        const need = s.words.reduce((a, w) => a + measure(w[0], SIZE) + space(SIZE), 0) / ROOM;
        if (page.words.length && row + need + x / ROOM > ROWS && row >= ROWS / 2) open();
        let marked = 0;
        s.words.forEach(([text, start], i) => {
          const w = measure(text, SIZE);
          if (x && x + w > ROOM) { x = 0; row++; }
          if (row >= ROWS) open();
          marked = Math.max(marked - 1, marks.get(start) || 0);
          const end = s.words[i + 1]?.[1] ?? s.end;
          page.words.push({ text, x: LEFT + x, y: TOP + SIZE + row * SIZE * LEAD, w, size: SIZE, start, time: Math.max(.12, Math.min(.5, (end - start) * .85)), key: marked > 0 });
          x += w + space(SIZE);
        });
      }
    });
    this.pages = this.pages.filter(p => p.words.length);
  }
  pageAt(t) { return Math.max(0, this.pages.findLastIndex(p => t >= p.words[0].start - .05)); }
  heading(ctx, p) {
    let size = 40;
    while (size > 24 && layout(p.title, size, ROOM).rows > 1) size -= 2;
    const end = Math.max(...layout(p.title, size, ROOM).words.map(w => w.x + w.w));
    say(ctx, p.title, LEFT, 22, size, p.tint, { width: ROOM });
    line(ctx, [[LEFT, 76], [LEFT + end, 73]], p.tint, 3.5);
  }
  // Everything said by time t. `kept` holds the finished words so only the newest is drawn again.
  draw(ctx, index, t, kept) {
    const p = this.pages[index];
    if (kept.page !== index || t < kept.t) {
      kept.canvas ??= Object.assign(document.createElement('canvas'), { width: ctx.canvas.width, height: ctx.canvas.height });
      kept.ctx ??= kept.canvas.getContext('2d', { willReadFrequently: true });
      kept.ctx.setTransform(ctx.getTransform());
      clean(kept.ctx, W, H);
      this.heading(kept.ctx, p);
      kept.page = index; kept.done = 0;
    }
    kept.t = t;
    const ink = (c, w, part) => { const tip = write(c, w, w.key ? p.tint : CHALK, part); if (w.key && part === 1) line(c, [[w.x - 3, w.y + 9], [w.x + w.w + 3, w.y + 7]], p.tint, 2.6); return tip; };
    while (kept.done < p.words.length && t >= p.words[kept.done].start + p.words[kept.done].time) ink(kept.ctx, p.words[kept.done++], 1);
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(kept.canvas, 0, 0); ctx.restore();
    const now = p.words[kept.done];
    if (now && t > now.start) ink(ctx, now, Math.max(.02, (t - now.start) / now.time));
  }
  // Rings the words an answer came from, or every mention of a term.
  ring(ctx, index, times) {
    const p = this.pages[index];
    for (const t of times) { const w = p.words.findLast(x => x.start <= t + .02); if (w && t < p.words.at(-1).start + 1) loop(ctx, w.x + w.w / 2, w.y - 13, w.w / 2 + 16, 31, TINTS[2], 3.4, t); }
  }
  wordAt(index, [x, y]) { return this.pages[index].words.find(w => x > w.x - 8 && x < w.x + w.w + 8 && y > w.y - 40 && y < w.y + 20); }
}
// What the hall shows before anything plays: the title, and what the lecture covers.
export function titleBoard(ctx, lecture) {
  clean(ctx, W, H);
  let size = 92, l;
  do { size -= 6; l = layout(lecture.title, size, W - 130, { lead: 1.12, align: 'center' }); } while (size > 34 && (l.rows > 2 || l.height > 210));
  const y = 46;
  for (const w of l.words) write(ctx, { ...w, x: w.x + 65, y: w.y + y }, CHALK, 1, 1.1);
  const list = lecture.notes.chapters, show = list.slice(0, list.length > 4 ? 3 : 4), from = y + l.height + 34, gap = Math.min(58, (H - from - 30) / (show.length + (list.length > 4)));
  line(ctx, [[W / 2 - 150, from - 16], [W / 2 + 150, from - 20]], TINTS[0], 4);
  show.forEach((c, i) => { let s = Math.min(36, gap * .72); while (s > 18 && layout(c.title, s, 720).rows > 1) s -= 2; say(ctx, `${i + 1}. ${c.title}`, 180, from + 6 + i * gap, s, TINTS[i % TINTS.length], { width: 780 }); });
  if (list.length > 4) say(ctx, `and ${list.length - 3} more`, 180, from + 6 + 3 * gap, Math.min(32, gap * .66), CHALK);
}
export function sideBoards(hall, lecture) {
  hall.side(0, ctx => {
    say(ctx, 'Key words', 36, 24, 40, TINTS[0]); line(ctx, [[36, 82], [230, 79]], TINTS[0], 3);
    lecture.notes.terms.slice(0, 7).forEach((t, i) => say(ctx, t.name, 50, 100 + i * 56, 36, CHALK, { width: 2000 }));
  });
  hall.side(1, ctx => { // the forgetting curve, with and without reviews
    say(ctx, 'How much you keep', 36, 24, 38, TINTS[1]);
    line(ctx, [[60, 110], [60, 440], [560, 438]], CHALK, 4);
    line(ctx, Array.from({ length: 12 }, (_, i) => [64 + i * 44, 420 - 290 * Math.exp(-i / 2.4)]), TINTS[2], 5, { bend: true });
    for (let k = 0; k < 4; k++) { const a = 64 + [0, 70, 180, 330][k], b = 64 + [70, 180, 330, 490][k], low = [210, 190, 172, 158][k]; line(ctx, [[a, 130], [(a + b) / 2, (130 + low) / 2 + 12], [b, low]], TINTS[3], 4.5, { bend: true }); if (k < 3) line(ctx, [[b, low], [b, 130]], TINTS[3], 3); }
    say(ctx, 'never reviewed', 290, 356, 29, TINTS[2]); say(ctx, 'reviewed', 400, 196, 29, TINTS[3]); say(ctx, 'days', 490, 448, 28, CHALK);
  });
}
// Writes words as they arrive, and starts a clean board when the last one is full.
export class Writer {
  constructor(canvas, title = '') {
    Object.assign(this, { canvas, title, queue: [], now: null });
    const dpr = 1.5;
    canvas.width = W * dpr; canvas.height = H * dpr;
    this.ctx = canvas.getContext('2d', { willReadFrequently: true }); this.ctx.scale(dpr, dpr);
    this.base = Object.assign(document.createElement('canvas'), { width: canvas.width, height: canvas.height });
    this.back = this.base.getContext('2d', { willReadFrequently: true }); this.back.scale(dpr, dpr);
    slateReady.then(() => { this.fresh(); this.show(); });
  }
  fresh() {
    clean(this.back, W, H); this.x = 0; this.row = 0;
    if (!this.title) return;
    let size = 40;
    while (size > 22 && layout(this.title, size, ROOM).rows > 1) size -= 2;
    say(this.back, this.title, LEFT, 22, size, TINTS[0], { width: ROOM }); line(this.back, [[LEFT, 76], [W - LEFT, 73]], TINTS[0], 3.5);
  }
  show() { this.ctx.drawImage(this.base, 0, 0, W, H); }
  add(words) { this.queue.push(...words); this.frame ??= requestAnimationFrame(t => this.step(t)); }
  step(now) {
    this.frame = null;
    if (this.gone) return;
    if (!this.now && this.queue.length) {
      const text = this.queue.shift(), w = measure(text, SIZE);
      if (this.x && this.x + w > ROOM) { this.x = 0; this.row++; }
      if (this.row >= ROWS) this.fresh();
      this.now = { text, x: LEFT + this.x, y: TOP + SIZE + this.row * SIZE * LEAD, size: SIZE, start: now, time: calm() ? 1 : Math.max(50, 260 - this.queue.length * 6) };
      this.x += w + space(SIZE);
    }
    if (this.now) {
      const part = Math.min(1, (now - this.now.start) / this.now.time);
      if (part === 1) { write(this.back, this.now); this.show(); this.now = null; } else { this.show(); if (part > 0) write(this.ctx, this.now, CHALK, part); }
    }
    if (this.now || this.queue.length) this.frame = requestAnimationFrame(t => this.step(t));
  }
  stop() { this.gone = true; }
}
