// The lecture player. Paused, you see the whole lecture as a galaxy; press play and you fly into the voice.
import { Sound, TINTS } from './world.js';
import { Flight } from './flight.js';
import { h, icon, clock, toast } from './lib.js';

const OUT = { dive: 0, tilt: .82, dist: 18, rest: 1, gas: .5, offX: .3, offY: .08 };
export class Player extends Flight {
  constructor({ lecture, audio, spectrogram, speed = 1, start = 0 }) {
    super({ look: { ...OUT, glow: .5 }, label: `The sound of ${lecture.title || 'this lecture'} as a galaxy`, ease: 1.9 });
    Object.assign(this, { lecture, at: start, marker: true, stopAt: null, listeners: new Set() });
    this.aim({ hour: this.hourAt(start) }, true);
    const { duration, notes } = lecture;
    this.audio = new Audio();
    this.audio.preload = 'metadata';
    this.audio.src = audio;
    this.audio.defaultPlaybackRate = this.audio.playbackRate = speed;
    if (start) this.audio.currentTime = start;
    this.overview = h('canvas', { class: 'overview', tabindex: 0, role: 'slider', 'aria-label': 'Position in the lecture', 'aria-valuemin': 0, 'aria-valuemax': Math.round(duration) });
    this.tip = h('div', { class: 'tip', hidden: true });
    this.button = h('button', { class: 'playbtn', 'aria-label': 'Play', onclick: () => this.toggle() }, icon('play'));
    this.big = h('button', { class: 'bigplay', onclick: () => this.toggle() }, icon('play'), h('span', {}, start ? `Continue from ${clock(start)}` : 'Fly into this lecture'));
    this.now = h('b', {}, clock(start));
    this.title = h('span', { class: 'chapter-now' });
    this.rate = h('button', { class: 'tool', 'aria-label': 'Playback speed', title: 'Playback speed', onclick: () => {
      const all = [.75, 1, 1.25, 1.5, 1.75, 2];
      this.audio.playbackRate = all[(all.indexOf(this.audio.playbackRate) + 1) % all.length];
      this.rate.textContent = `${this.audio.playbackRate}×`;
    } }, `${speed}×`);
    const full = document.fullscreenEnabled ? h('button', { class: 'tool', 'aria-label': 'Full screen', title: 'Full screen (F)', onclick: () => this.cinema() }, icon('expand')) : null;
    this.grow = h('span', { hidden: true });
    this.ticks = notes.chapters.slice(1).map(c => h('i', { style: { left: `${c.start / duration * 100}%` } }));
    this.dock = h('div', { class: 'dock' }, this.button, h('div', { class: 'strip' }, h('div', { class: 'strip-top' }, this.title, h('span', { class: 'time' }, this.now, ` / ${clock(duration)}`)),
      h('div', { class: 'overview-wrap' }, this.tip, this.overview, this.ticks)), this.grow, this.rate, full);
    this.el = h('div', { class: 'stage dark' }, this.view, this.big, this.dock);

    this.audio.addEventListener('play', () => { this.face(); this.aim({ glow: 1, dive: 1 }); });
    this.audio.addEventListener('pause', () => { this.face(); this.aim({ glow: .5, dive: 0 }); this.emit('pause'); });
    this.audio.addEventListener('seeked', () => { this.at = this.audio.currentTime; this.draw(); });
    this.audio.addEventListener('error', () => this.audio.getAttribute('src') && toast('The recording couldn’t be loaded. Notes and flashcards still work.'));
    this.dragging();
    this.sizes.observe(this.overview);
    this.layout();
    Sound.load(spectrogram).then(sound => { Object.assign(sound, { chapters: notes.chapters, span: duration }); this.sound = sound; this.skyline = null; this.draw(); }).catch(() => toast('The galaxy couldn’t be loaded. Everything else still works.'));
  }
  hourAt(t) { return .98 * t / this.lecture.duration; }
  layout() { this.tell(this.lecture); this.fit(); }
  measure() { super.measure(); this.fit(); }
  // Names on the stars keep clear of the title.
  fit() { this.keepout = this.w > 860 ? [0, this.h * .4, this.w * .46, this.h] : [0, this.h * .5, this.w, this.h]; }
  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit(kind) { for (const fn of this.listeners) fn(this.at, kind); }
  get playing() { return !!this.audio && !this.audio.paused; }
  get moving() { return this.playing || super.moving; }
  face() {
    this.button.replaceChildren(icon(this.playing ? 'pause' : 'play'));
    this.button.setAttribute('aria-label', this.playing ? 'Pause' : 'Play');
    this.el.classList.toggle('playing', this.playing);
  }
  cinema() { document.fullscreenElement ? document.exitFullscreen() : this.el.requestFullscreen().catch(() => toast('Full screen isn’t available here.')); }
  toggle() { this.playing ? this.audio.pause() : this.play(); }
  play(from = null, until = null) {
    if (from != null) this.seek(from);
    this.stopAt = until;
    this.audio.play().catch(e => e.name !== 'AbortError' && toast('This recording can’t be played in your browser.'));
  }
  seek(t) {
    const old = this.at + this.slip;
    this.at = Math.min(this.lecture.duration - .05, Math.max(0, t));
    if (!this.held) this.jump(old, this.at);
    this.audio.currentTime = this.at;
    this.stopAt = null;
    this.want.hour = this.hourAt(this.at);
    this.draw();
    this.emit('seek');
  }
  point(from, to) { this.range = from == null ? null : [from, to]; this.paintOverview(); }
  pin(times) { this.pins = times; this.draw(); }
  sentenceAt(t) { return Math.max(0, this.lecture.sentences.findLastIndex(s => t >= s.start - .05)); }
  chapterAt(t) { return Math.max(0, this.lecture.notes.chapters.findLastIndex(c => t >= c.start - .05)); }

  step(dt) {
    if (this.playing) {
      // The audio clock updates in steps; glide between them so the flight stays smooth.
      const real = this.audio.currentTime, guess = this.at + dt * this.audio.playbackRate;
      this.at = Math.abs(real - guess) > .12 ? real : guess + (real - guess) * .1;
      if (this.stopAt != null && real >= this.stopAt) { this.audio.pause(); this.stopAt = null; }
      this.want.hour = this.hourAt(this.at);
      this.emit('time');
    }
  }
  paint(dt) {
    this.want.rest = this.at > 1 ? .4 : 1; // once you've started, the part still to come waits in the dark
    super.paint(dt);
    this.paintOverview();
    this.now.textContent = clock(this.at);
    this.overview.setAttribute('aria-valuenow', Math.round(this.at));
    const chapter = this.chapterAt(this.at), name = this.lecture.notes.chapters[chapter]?.title || '';
    this.overview.setAttribute('aria-valuetext', `${clock(this.at)}, ${name}`);
    if (chapter !== this.chapter) { this.chapter = chapter; this.title.textContent = name; }
  }

  dragging() {
    let from = null, moved = false;
    const spot = e => { const b = this.view.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top; return this.spots?.find(s => x > s.box[0] && x < s.box[2] && y > s.box[1] && y < s.box[3]); };
    this.view.addEventListener('pointerdown', e => { from = { x: e.clientX, y: e.clientY, t: this.at, on: this.playing, spin: this.spin, spot: spot(e) }; moved = false; });
    this.view.addEventListener('pointermove', e => { if (!from) { const s = spot(e); if (this.hover !== s?.t) { this.hover = s?.t; this.draw(); } } });
    this.view.addEventListener('pointermove', e => {
      if (!from || (!moved && Math.abs(e.clientX - from.x) < 6)) return;
      if (!moved) this.view.setPointerCapture(e.pointerId);
      moved = true;
      if (!from.on) { this.spin = from.spin - (e.clientX - from.x) / 260; this.draw(); return; } // paused: turn the galaxy
      this.held = true;
      this.seek(from.t - (e.clientX - from.x) / 60);
    });
    const drop = () => { if (from && !moved) from.spot ? this.play(from.spot.t) : this.toggle(); from = null; this.held = false; };
    this.view.addEventListener('pointerup', drop);
    this.view.addEventListener('pointercancel', () => { from = null; this.held = false; });
    const at = e => { const b = this.overview.getBoundingClientRect(); return Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * this.lecture.duration; };
    let hold = false;
    this.overview.addEventListener('pointerdown', e => { hold = true; this.overview.setPointerCapture(e.pointerId); this.seek(at(e)); });
    for (const end of ['pointerup', 'pointercancel']) this.overview.addEventListener(end, () => { hold = false; });
    this.overview.addEventListener('pointermove', e => {
      const t = at(e), s = this.lecture.sentences[this.sentenceAt(t)], w = this.overview.clientWidth;
      if (hold) this.seek(t);
      this.tip.hidden = false;
      this.tip.replaceChildren(h('b', {}, clock(t)), ` ${s.text.length > 140 ? s.text.slice(0, 138).trimEnd() + '…' : s.text}`);
      this.tip.style.left = `${Math.min(w - this.tip.offsetWidth, Math.max(0, t / this.lecture.duration * w - this.tip.offsetWidth / 2))}px`;
    });
    this.overview.addEventListener('pointerleave', () => { this.tip.hidden = true; });
    this.overview.addEventListener('keydown', e => {
      const step = { ArrowLeft: -5, ArrowRight: 5, PageDown: -30, PageUp: 30, Home: -1e9, End: 1e9 }[e.key];
      if (step) { e.preventDefault(); e.stopPropagation(); this.seek(this.at + step); }
    });
  }

  paintOverview() {
    const c = this.overview, w = Math.min(4000, c.clientWidth), H = c.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2), total = this.lecture.duration;
    if (!w) return;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(H * dpr); this.skyline = null; }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, H);
    if (!this.skyline) this.skyline = skyline(this.sound, w, H, dpr);
    ctx.drawImage(this.skyline, 0, 0, w, H);
    const x = this.at / total * w;
    ctx.fillStyle = 'rgba(12,13,20,.66)';
    if (this.range) { const a = this.range[0] / total * w, b = Math.max(a + 4, this.range[1] / total * w); ctx.fillRect(0, 0, a, H); ctx.fillRect(b, 0, w - b, H); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.strokeRect(a, 1, b - a, H - 2); }
    else ctx.fillRect(x, 0, w - x, H);
    ctx.fillStyle = '#ffe2a0';
    for (const t of this.pins) { const px = t / total * w; ctx.fillRect(px - 1, 0, 2, H); ctx.beginPath(); ctx.arc(Math.min(w - 4, Math.max(4, px)), 5, 4, 0, 7); ctx.fill(); }
    ctx.fillStyle = '#fff';
    ctx.fillRect(Math.min(w - 2, Math.max(0, x - 1)), 0, 2.5, H);
  }
  destroy() {
    this.listeners.clear();
    this.audio.pause();
    this.audio.removeAttribute('src');
    this.audio.load();
    if (document.fullscreenElement) document.exitFullscreen();
    super.destroy();
  }
}

// The whole recording as a strip of light: height is loudness, colour is the chapter.
export function skyline(sound, w, H, dpr = 1) {
  const c = document.createElement('canvas'), n = Math.min(1200, Math.max(2, Math.floor(w / 3)));
  c.width = w * dpr; c.height = H * dpr;
  if (!sound?.cells) return c;
  const ctx = c.getContext('2d'), chapters = sound.chapters || [{ start: 0 }], raw = Array.from({ length: n }, (_, i) => {
    const from = Math.floor(i / n * sound.length), to = Math.max(from + 1, Math.floor((i + 1) / n * sound.length)), stride = Math.max(1, Math.floor((to - from) / 30));
    let sum = 0, count = 0;
    for (let t = from; t < to; t += stride) for (let k = 0; k < sound.bands; k += 2) { sum += sound.cells[t * sound.bands + k]; count++; }
    return sum / count;
  });
  ctx.scale(dpr, dpr);
  const top = Math.max(1, ...raw);
  raw.forEach((v, i) => {
    const t = (i + .5) / n * (sound.span || sound.seconds), k = Math.max(0, chapters.findLastIndex(x => t >= x.start)), size = Math.max(2, (v / top) ** 1.4 * H * .92);
    ctx.fillStyle = TINTS[k % TINTS.length];
    ctx.beginPath(); ctx.roundRect(i / n * w, (H - size) / 2, Math.max(1, w / n - 1), size, 1); ctx.fill();
  });
  return c;
}
