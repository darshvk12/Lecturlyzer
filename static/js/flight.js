// A view onto the galaxy: the drawing loop, the easing, the names on the stars, and the words flying in.
import { World, NOW, SPEED, skyAt, css } from './world.js';
import { h, calm } from './lib.js';

const smooth = t => { t = Math.min(1, Math.max(0, t)); return t * t * (3 - 2 * t); };
const LOW = -2.5; // how far below the eye the words fly
const FONT = size => `420 ${size}px Reader, Georgia, serif`;

// Group a transcript into short lines, the way someone would read it aloud.
export function phrases(lecture) {
  const lines = [];
  for (const s of lecture.sentences) {
    let line = null, size = 0;
    for (const [text, t] of s.words) {
      const last = line?.words.at(-1);
      if (!line || size + text.length > 24 || t - last.t > 1.3 || /[,;:]$/.test(last.text) && size > 12) { line = { start: t, words: [] }; lines.push(line); size = 0; }
      line.words.push({ text, t });
      size += text.length + 1;
    }
  }
  lines.forEach((l, i) => { const next = lines[i + 1]?.start ?? Infinity; l.hold = Math.min(next, l.words.at(-1).t + 1.6); });
  return lines;
}

export class Flight {
  /* look: dive 0 sees the whole galaxy, 1 flies through the voice; tilt, dist, offX and offY place it; hour picks the gas;
     rise 0 is an empty sky; rest is how bright the unheard part stays. Everything eases towards what was last asked for. */
  constructor({ sound = null, drift = .5, look = {}, maxPixels, label = null, ease = 1.6 } = {}) {
    Object.assign(this, { sound, drift: calm() ? 0 : drift, at: 6, slip: 0, ease, pins: [], signs: [], lines: [], words: 1, labels: [], spin: 0, turn: .035, range: null });
    this.want = { hour: 0, rise: 1, glow: 0, dive: 0, tilt: .95, dist: 20, offX: 0, offY: 0, rest: 1, gas: .5, dim: 1, names: 1, ...look };
    this.look = { ...this.want };
    this.land = h('canvas', { class: 'land' });
    this.text = h('canvas', { class: 'text' });
    this.view = h('div', { class: 'world', ...(label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': 'true' }) }, this.land, this.text);
    this.pointer = { x: 0, y: 0, tx: 0, ty: 0 };
    try { this.world = new World(this.land, { maxPixels }); this.world.onrestore = () => this.draw(); } catch (error) { if (error.message !== 'no-webgl') console.error(error); this.land.hidden = true; }
    this.move = e => { if (e.pointerType === 'mouse' && !calm()) { this.pointer.tx = e.clientX / innerWidth * 2 - 1; this.pointer.ty = e.clientY / innerHeight * 2 - 1; } };
    addEventListener('pointermove', this.move, { passive: true });
    this.sizes = new ResizeObserver(() => { this.measure(); this.draw(); });
    this.sizes.observe(this.view);
    this.seen = new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible) this.run(); });
    this.seen.observe(this.view);
    Promise.all([document.fonts.load(FONT(40)), document.fonts.load('500 15px Instrument')]).then(() => { for (const l of this.labels) l.width = null; this.measured = false; this.draw(); });
    this.slow = 0;
  }
  aim(look, now = false) { Object.assign(this.want, look); if (now || calm()) Object.assign(this.look, look); this.draw(); this.run(); }
  jump(from, to) { if (!calm()) this.slip = Math.max(-14, Math.min(14, from - to)); }
  get moving() { return !calm(); }
  step() {} // subclasses advance time here

  measure() {
    const w = this.view.clientWidth, H = this.view.clientHeight;
    if (!w || !H) return;
    this.world?.resize(w, H);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.text.width = w * dpr; this.text.height = H * dpr;
    this.text.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = w; this.h = H;
  }
  draw() { this.queued ??= requestAnimationFrame(() => { this.queued = null; if (!this.looping) this.paint(0); }); }
  run() {
    if (this.looping || this.gone) return;
    this.looping = true;
    let last = performance.now(), skip = false;
    const tick = now => {
      if (this.gone || !this.visible || !this.moving) { this.looping = false; if (!this.gone) this.paint(0); return; }
      requestAnimationFrame(tick);
      const gap = (now - last) / 1000;
      // Scenery alone is fine at half the frames; anything playing gets them all.
      skip = !skip;
      if (!this.playing && !this.busy && skip && gap < .024) return;
      last = now;
      // If this computer can't keep up, draw fewer pixels rather than fewer frames.
      if (gap < .5) this.slow = this.slow * .95 + (gap > (this.playing ? .021 : .042) ? .05 : 0);
      if (this.slow > .6 && this.world && this.world.maxPixels > (gap > .042 ? 3e5 : 9e5)) { this.world.maxPixels *= .6; this.slow = 0; this.measure(); }
      this.paint(Math.min(.1, gap));
    };
    requestAnimationFrame(tick);
  }
  paint(dt) {
    if (!this.view.isConnected || this.gone) return;
    if (!this.w) this.measure();
    if (!this.w) return;
    this.step(dt);
    if (!calm()) this.spin += dt * this.turn;
    const k = 1 - Math.exp(-dt * this.ease);
    this.busy = false;
    for (const key in this.want) { const d = this.want[key] - this.look[key]; if (Math.abs(d) > .002) this.busy = true; this.look[key] += d * k; }
    this.slip *= Math.exp(-dt * 5);
    const p = this.pointer, f = 1 - Math.exp(-dt * 2.5);
    p.x += (p.tx - p.x) * f; p.y += (p.ty - p.y) * f;
    const at = this.at + this.slip, look = { ...this.look, spin: this.spin, range: this.range, lookX: p.x, lookY: p.y };
    if (this.w < 860) { look.offX = 0; look.offY = Math.max(look.offY, .3); } // a narrow screen keeps the galaxy above the words
    if (this.world) this.world.render({ sound: this.sound, at, ...look });
    else { const s = skyAt(look.hour); this.view.style.background = `radial-gradient(circle at 60% 45%, ${css(s.edge)}, ${css(s.gas.map(v => v * .4))} 22%, ${css(s.deep)} 65%)`; }
    this.write(at);
  }

  write(at) {
    const ctx = this.text.getContext('2d');
    ctx.clearRect(0, 0, this.w, this.h);
    this.spots = [];
    if (!this.world) return;
    const inside = smooth((this.look.dive - .6) / .35), outside = smooth((.4 - this.look.dive) / .35);
    if (outside > 0) this.map(ctx, at, outside);
    this.shown = this.words * inside;
    if (this.shown < .01) return;
    for (const t of this.pins) this.beam(ctx, t - at);
    if (!this.lines.length) return;
    if (!this.measured) {
      ctx.font = FONT(100);
      const space = ctx.measureText(' ').width;
      for (const l of [...this.lines, ...this.signs]) { let x = 0; for (const w of l.words) { w.x = x; w.width = ctx.measureText(w.text).width; x += w.width + space; } l.width = x - space; }
      this.measured = true;
    }
    ctx.textBaseline = 'alphabetic';
    let lo = 0, hi = this.lines.length;
    while (lo < hi) { const m = (lo + hi) >> 1; this.lines[m].hold < at - .6 ? lo = m + 1 : hi = m; }
    const show = [];
    let next = 0; // the line being spoken, and one more on its way
    for (let i = lo; i < this.lines.length && this.lines[i].start < at + 7 && next < 1; i++) { show.push(this.lines[i]); if (this.lines[i].start > at) next++; }
    for (const sign of this.signs) if (sign.start > at + 1.5 && sign.start < at + 13) this.sign(ctx, sign, sign.start - at);
    for (const line of show.reverse()) this.line(ctx, line, at);
    ctx.globalAlpha = 1;
    ctx.shadowBlur = 0;
  }
  line(ctx, line, at) {
    const ahead = line.start - at, over = at - line.hold + .16; // gone by the time the next line lands
    let z = NOW, alpha = 1, y = LOW;
    if (ahead > 0) { z = NOW + ahead * SPEED * .8 + 12 * smooth(ahead / .25); alpha = .85 * smooth((7 - ahead) / 3); }
    else if (over > 0) { z = NOW - over * 9; alpha = 1 - over / .16; y = LOW - over * 2.5; }
    if (alpha <= .01) return;
    const now = this.world.project(0, LOW, -NOW), p = this.world.project(0, y, -z);
    if (!p) return;
    const fit = Math.min(now.unit * this.h * .8, this.w * .88 / (line.width / 100), 76) / (now.unit * this.h), size = p.unit * this.h * fit;
    if (size < 7) return;
    ctx.font = FONT(size);
    // The letters change shape a little with size, so space them for the size they're drawn at.
    const gap = ctx.measureText(' ').width, wide = line.words.map(w => ctx.measureText(w.text).width + gap), base = p.y * this.h;
    let x = p.x * this.w - (wide.reduce((a, b) => a + b) - gap) / 2;
    ctx.shadowColor = 'rgba(4,5,10,.85)';
    ctx.shadowBlur = size * .32;
    line.words.forEach((w, i) => {
      const said = at >= w.t, current = said && ahead <= 0 && at < (line.words[i + 1]?.t ?? line.hold);
      ctx.globalAlpha = this.shown * alpha * (ahead > 0 ? .9 : said ? 1 : .62);
      ctx.fillStyle = current ? '#ffd9a0' : '#fff';
      ctx.fillText(w.text, x, base - (current ? size * .07 : 0));
      x += wide[i];
    });
  }
  sign(ctx, sign, ahead) { // chapter names wait ahead and pass overhead
    const p = this.world.project(0, 3.1, -(NOW + ahead * SPEED));
    if (!p || p.y < -.1) return;
    const size = Math.min(p.unit * this.h * 1.35, this.w * .8 / (sign.width / 100));
    ctx.font = FONT(size);
    ctx.shadowColor = 'rgba(4,5,10,.55)'; ctx.shadowBlur = size * .3;
    ctx.globalAlpha = this.shown * smooth((13 - ahead) / 4) * smooth((ahead - 1.5) / 1.6);
    ctx.fillStyle = '#fff';
    const title = sign.title ??= sign.words.map(w => w.text).join(' ');
    ctx.fillText(title, p.x * this.w - ctx.measureText(title).width / 2, p.y * this.h);
  }
  beam(ctx, ahead) { // a mention of the chosen term: a bright star on the way
    if (ahead < -1 || ahead > 16) return;
    const p = this.world.project(0, 2, -(NOW + ahead * SPEED));
    if (p) this.flare(ctx, p.x * this.w, p.y * this.h, Math.max(3, p.unit * this.h * .5), this.shown * smooth((16 - ahead) / 5) * smooth(ahead + 1));
  }
  flare(ctx, x, y, size, alpha, tint = '255,214,150') {
    const g = ctx.createRadialGradient(x, y, 0, x, y, size * 4);
    g.addColorStop(0, `rgba(255,255,255,${alpha})`); g.addColorStop(.12, `rgba(${tint},${alpha * .8})`); g.addColorStop(.4, `rgba(${tint},${alpha * .14})`); g.addColorStop(1, `rgba(${tint},0)`);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = g;
    ctx.fillRect(x - size * 4, y - size * 4, size * 8, size * 8);
    ctx.restore();
  }
  // Seen from outside: names on the stars, the chosen term as a constellation, and where you are.
  map(ctx, at, alpha) {
    const total = this.total;
    if (!total) return;
    const place = t => { const p = this.world.place(Math.min(1, t / total)); return p && { x: p.x * this.w, y: p.y * this.h }; };
    ctx.save();
    if (this.pins.length) {
      const stars = this.pins.map(place).filter(Boolean);
      ctx.globalAlpha = alpha; ctx.strokeStyle = 'rgba(255,226,170,.75)'; ctx.lineWidth = 1.5; ctx.shadowColor = '#ffc37a'; ctx.shadowBlur = 12;
      ctx.beginPath(); stars.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.stroke(); ctx.shadowBlur = 0;
      for (const p of stars) this.flare(ctx, p.x, p.y, 9, alpha);
    }
    const taken = [], here = this.marker && place(at);
    if (here) {
      this.flare(ctx, here.x, here.y, 11, alpha);
      ctx.globalAlpha = alpha; ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(here.x, here.y, 15, 0, 7); ctx.stroke();
      taken.push([here.x - 20, here.y - 20, here.x + 20, here.y + 20]);
    }
    ctx.textBaseline = 'middle';
    alpha *= this.look.names;
    if (alpha > .02) for (const l of this.labels) {
      if (l.small && (this.w < 700 || this.pins.length)) continue;
      const p = place(l.t), size = l.small ? 15 : this.w < 700 ? 17 : 23;
      if (!p) continue;
      ctx.font = l.small ? `500 ${size}px Instrument, 'Segoe UI', sans-serif` : `440 ${size}px Reader, Georgia, serif`;
      l.width ??= {}; const width = l.width[size] ??= ctx.measureText(l.text).width, y = p.y - (l.small ? 24 : 34), x = Math.min(this.w - width - 16, Math.max(16, p.x + 12)), box = [x - 8, y - size, x + width + 8, y + size];
      if (y < 90 || p.y > this.h - 120 || p.x < 0 || p.x > this.w || taken.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
      if (this.keepout && box[0] < this.keepout[2] && box[2] > this.keepout[0] && box[1] < this.keepout[3] && box[3] > this.keepout[1]) continue;
      taken.push(box);
      this.spots.push({ box, t: l.go });
      const hot = this.hover === l.go;
      this.flare(ctx, p.x, p.y, l.small ? 5 : 8, alpha);
      ctx.globalAlpha = alpha * (l.small ? .55 : .8); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(p.x + 8, y); ctx.stroke();
      ctx.globalAlpha = alpha * (l.small && !hot ? .85 : 1); ctx.shadowColor = '#04050a'; ctx.shadowBlur = 9; ctx.fillStyle = hot ? '#ffd9a0' : '#fff';
      ctx.fillText(l.text, x, y); ctx.fillText(l.text, x, y); ctx.shadowBlur = 0;
    }
    ctx.restore();
  }
  tell(lecture, words = true) {
    this.lines = words ? phrases(lecture) : [];
    this.signs = lecture.notes.chapters.map(c => ({ start: c.start, words: c.title.split(' ').map(text => ({ text })) }));
    const name = t => t[0].toUpperCase() + t.slice(1);
    this.total = lecture.duration;
    this.labels = [...lecture.notes.chapters.map(c => ({ t: (c.start + c.end) / 2, go: c.start, text: c.title })), ...lecture.notes.terms.slice(0, 9).map(t => ({ t: t.at[0], go: Math.max(0, t.at[0] - 1), text: name(t.name), small: true }))];
    this.measured = false;
  }
  destroy() { this.gone = true; removeEventListener('pointermove', this.move); this.sizes.disconnect(); this.seen.disconnect(); this.world?.destroy(); }
}

// Scenery behind a page. It keeps turning, slowly.
export class Backdrop extends Flight {
  step(dt) { if (this.follow) { this.at = this.follow(dt); return; } this.at += dt * this.drift + (this.rush || 0) * dt; this.spin += (this.rush || 0) * dt * .05; this.rush = (this.rush || 0) * Math.exp(-dt * 2.2); }
  surge(amount = 5) { if (!calm()) { this.rush = amount; this.spin += .02; this.run(); } }
}
