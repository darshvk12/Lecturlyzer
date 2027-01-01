// The lecture player. From the back row you see the whole hall; press play and you move to the board as it fills with what is said.
import { Hall } from './hall.js';
import { Script, titleBoard, sideBoards } from './script.js';
import { slateReady, TINTS } from './chalk.js';
import { Sound, strip } from './sound.js';
import { h, icon, clock, toast } from './lib.js';

export class Player {
  constructor({ lecture, audio, spectrogram, speed = 1, start = 0 }) {
    const { duration, notes } = lecture;
    Object.assign(this, { lecture, at: start, stopAt: null, pins: [], range: null, listeners: new Set(), script: new Script(lecture), kept: {}, page: -1 });
    this.audio = new Audio();
    this.audio.preload = 'metadata';
    this.audio.src = audio;
    this.audio.defaultPlaybackRate = this.audio.playbackRate = speed;
    if (start) this.audio.currentTime = start;
    this.hall = new Hall({ near: start ? .72 : .3, label: `A chalkboard. ${lecture.title || 'This lecture'} is written on it as it plays; the same words are in the transcript below.`, tick: dt => this.step(dt), pick: spot => this.press(spot) });
    sideBoards(this.hall, lecture);
    this.overview = h('canvas', { class: 'overview', tabindex: 0, role: 'slider', 'aria-label': 'Position in the lecture', 'aria-valuemin': 0, 'aria-valuemax': Math.round(duration) });
    this.tip = h('div', { class: 'tip', hidden: true });
    this.button = h('button', { class: 'playbtn', 'aria-label': 'Play', onclick: () => this.toggle() }, icon('play'));
    this.big = h('button', { class: 'bigplay', onclick: () => this.toggle() }, icon('play'), h('span', {}, start ? `Carry on from ${clock(start)}` : 'Play this lecture'));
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
    this.el = h('div', { class: 'stage' }, this.hall.view, this.big, this.dock);

    this.audio.addEventListener('play', () => { this.face(); this.hall.aim(1); this.hall.wake(); });
    this.audio.addEventListener('pause', () => { this.face(); this.hall.aim(this.at < 1 ? .3 : .72); this.emit('pause'); });
    this.audio.addEventListener('seeked', () => { this.at = this.audio.currentTime; this.draw(); });
    this.audio.addEventListener('error', () => this.audio.getAttribute('src') && toast('The recording couldn’t be loaded. Notes and flashcards still work.'));
    this.handles();
    this.sizes = new ResizeObserver(() => this.paintOverview());
    this.sizes.observe(this.overview);
    slateReady.then(() => this.draw());
    Sound.load(spectrogram).then(sound => { this.sound = sound; this.picture = null; this.draw(); }).catch(() => toast('The sound strip couldn’t be loaded. Everything else still works.'));
  }
  layout() { this.script = new Script(this.lecture); this.kept = {}; this.page = -1; }
  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit(kind) { for (const fn of this.listeners) fn(this.at, kind); }
  get playing() { return !this.audio.paused; }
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
    this.at = Math.min(this.lecture.duration - .05, Math.max(0, t));
    this.audio.currentTime = this.at;
    this.stopAt = null;
    this.draw();
    this.emit('seek');
  }
  // Press a word on the board to hear it again. Press anywhere else to play or pause.
  press(spot) {
    const word = spot && this.page >= 0 && this.script.wordAt(this.page, spot);
    word && word.start <= this.at ? this.play(word.start) : this.toggle();
  }
  point(from, to) { this.range = from == null ? null : [from, to]; this.paintOverview(); }
  pin(times) { this.pins = times; this.draw(); }
  sentenceAt(t) { return Math.max(0, this.lecture.sentences.findLastIndex(s => t >= s.start - .05)); }
  chapterAt(t) { return Math.max(0, this.lecture.notes.chapters.findLastIndex(c => t >= c.start - .05)); }

  step(dt) {
    if (!this.playing) return false;
    // The audio clock updates in steps; glide between them so the writing stays smooth.
    const real = this.audio.currentTime, guess = this.at + dt * this.audio.playbackRate;
    this.at = Math.abs(real - guess) > .12 ? real : guess + (real - guess) * .1;
    if (this.stopAt != null && real >= this.stopAt) { this.audio.pause(); this.stopAt = null; }
    if ((this.rest = (this.rest || 0) + dt) > .03) { this.rest = 0; this.draw(); this.emit('time'); } // chalk needs no more than 30 frames a second
    return true;
  }
  draw() {
    const page = this.at < .05 && !this.playing ? -1 : this.script.pageAt(this.at), hall = this.hall;
    if (page !== this.page) { if (this.page !== -1 || page > 0) hall.next(!this.playing); this.page = page; this.kept = {}; }
    if (page < 0) titleBoard(hall.ctx, this.lecture); else { this.script.draw(hall.ctx, page, this.at, this.kept); this.script.ring(hall.ctx, page, this.pins.filter(t => t <= this.at)); }
    hall.dirty();
    this.paintOverview();
    this.now.textContent = clock(this.at);
    this.overview.setAttribute('aria-valuenow', Math.round(this.at));
    const chapter = this.chapterAt(this.at), name = this.lecture.notes.chapters[chapter]?.title || '';
    this.overview.setAttribute('aria-valuetext', `${clock(this.at)}, ${name}`);
    if (chapter !== this.chapter) { this.chapter = chapter; this.title.textContent = name; this.title.style.setProperty('--tint', TINTS[chapter % TINTS.length]); }
  }
  handles() {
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
    const c = this.overview, w = Math.min(4000, c.clientWidth), H = Math.min(200, c.clientHeight), dpr = Math.min(devicePixelRatio || 1, 2), total = this.lecture.duration;
    if (!w) return;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(H * dpr); this.picture = null; }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, H);
    this.picture ??= strip(this.sound, this.lecture.notes.chapters, total, w, H, dpr);
    const x = this.at / total * w, show = (from, to, light) => { ctx.save(); ctx.beginPath(); ctx.rect(from, 0, to - from, H); ctx.clip(); ctx.globalAlpha = light; ctx.drawImage(this.picture, 0, 0, w, H); ctx.restore(); };
    if (this.range) { const a = this.range[0] / total * w, b = Math.max(a + 4, this.range[1] / total * w); show(0, a, .25); show(a, b, 1); show(b, w, .25); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.strokeRect(a, 1, b - a, H - 2); }
    else { show(0, x, 1); show(x, w, .42); }
    ctx.fillStyle = TINTS[2];
    for (const t of this.pins) { const px = t / total * w; ctx.fillRect(px - 1, 0, 2, H); ctx.beginPath(); ctx.arc(Math.min(w - 4, Math.max(4, px)), 5, 4, 0, 7); ctx.fill(); }
    ctx.fillStyle = '#fff';
    ctx.fillRect(Math.min(w - 2, Math.max(0, x - 1)), 0, 2.5, H);
  }
  destroy() {
    this.listeners.clear();
    this.audio.pause();
    this.audio.removeAttribute('src');
    this.audio.load();
    this.sizes.disconnect();
    if (document.fullscreenElement) document.exitFullscreen();
    this.hall.destroy();
  }
}
