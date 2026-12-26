import { h, api, calm, clock, toast, icon, fillIcons } from './lib.js';
import { Backdrop } from './flight.js';
import { sampleSound, sampleCovers } from './covers.js';
import { study } from './study.js';
import { TINTS } from './world.js';

const $ = (q, from = document) => from.querySelector(q), $$ = (q, from = document) => [...from.querySelectorAll(q)];
const sample = () => fetch('/static/sample/demo.json').then(r => { if (!r.ok) throw new Error('The sample lecture didn’t load. Reload the page to try again.'); return r.json(); });
fillIcons();
$('#site-menu').addEventListener('click', e => e.currentTarget.setAttribute('aria-expanded', $('#site-nav').classList.toggle('open')));
sampleCovers();
if ($('#demo')) sample().then(lecture => study($('#demo'), lecture, { demo: true })).catch(error => { $('#demo').textContent = error.message; });
else if (document.body.classList.contains('home')) home();
else scenery();

function poseOf(el) { return Object.fromEntries((el.dataset.look || '').split(';').filter(Boolean).map(p => p.split('=')).map(([k, v]) => [k, +v])); }
async function scenery() {
  const view = new Backdrop({ look: { names: 0, ...poseOf(document.body) } });
  $('#backdrop').append(view.view);
  view.at = 20;
  view.sound = await sampleSound();
  view.draw();
}

/* The home page is one galaxy. Scrolling moves the camera around it; the recording takes you inside. */
async function home() {
  const audio = new Audio('/static/sample/why-we-forget.mp3'), scenes = $$('.scene');
  audio.preload = 'none';
  let until = null, scrolled = 0;
  class Home extends Backdrop {
    get playing() { return !audio.paused; }
    get moving() { return super.moving || this.playing; }
    step(dt) {
      if (this.playing) {
        const real = audio.currentTime, guess = this.at + dt;
        this.at = Math.abs(real - guess) > .12 ? real : guess + (real - guess) * .1;
        if (until != null && real >= until) audio.pause();
        $('#hud-time').textContent = clock(real);
        for (const b of $$('.point')) b.classList.toggle('playing', real >= b.dataset.from - .05 && real < +b.dataset.to);
      } else super.step(dt);
    }
  }
  const POSE = { hour: 0, tilt: .8, dist: 18, offX: 0, offY: 0, gas: .5, names: 0, dim: 1 };
  const view = new Home({ drift: 0, ease: 2.4, look: { ...POSE, ...poseOf(scenes[0]) } });
  view.at = 0;
  let light = 1, near = 0, answer = []; // how much of the lecture is still remembered, and how close that section is
  $('#backdrop').append(view.view);
  const onscroll = () => {
    // Between the middles of two scenes, blend their views.
    const mid = scrollY + innerHeight / 2, spots = scenes.map(s => ({ at: s.offsetTop + s.offsetHeight / 2, look: { ...POSE, ...poseOf(s) } }));
    let i = spots.findIndex(s => s.at > mid);
    if (i < 0) i = spots.length;
    const a = spots[Math.max(0, i - 1)], b = spots[Math.min(spots.length - 1, i)], f = a === b ? 0 : Math.min(1, Math.max(0, (mid - a.at) / (b.at - a.at))), k = f * f * (3 - 2 * f), look = {};
    for (const key in POSE) look[key] = a.look[key] + (b.look[key] - a.look[key]) * k;
    const m = scenes.findIndex(s => s.classList.contains('memory'));
    view.pins = Math.abs(spots[2].at - mid) < innerHeight * .75 ? answer : []; // the constellation belongs to the question
    near = Math.max(0, 1 - Math.abs(mid - spots[m].at) / innerHeight * 1.2);
    view.aim({ ...look, dim: look.dim * (1 + (light - 1) * Math.min(1, near * 2)) });
  };
  addEventListener('scroll', onscroll, { passive: true });
  addEventListener('resize', onscroll);
  onscroll();

  dial(value => { light = value; onscroll(); });
  const play = (from, to = null) => {
    if (from != null) { view.jump(view.at, from); view.at = from; audio.currentTime = from; }
    until = to;
    audio.play().catch(e => e.name !== 'AbortError' && toast('This recording can’t be played in your browser.'));
  };
  const face = () => {
    $('#hud').hidden = audio.paused && !audio.currentTime;
    $('#hud-play').replaceChildren(icon(audio.paused ? 'play' : 'pause'));
    $('#hud-play').setAttribute('aria-label', audio.paused ? 'Play' : 'Pause');
    view.aim({ glow: audio.paused ? 0 : 1, dive: audio.paused ? 0 : 1 });
    if (audio.paused) { view.at = 0; view.slip = 0; }
    document.body.classList.toggle('flying', !audio.paused);
    if (audio.paused) for (const b of $$('.point.playing')) b.classList.remove('playing');
  };
  audio.addEventListener('play', face); audio.addEventListener('pause', face);
  $('#fly').addEventListener('click', () => audio.paused ? play(audio.currentTime || 26) : audio.pause());
  $('#hud-play').addEventListener('click', () => audio.paused ? play() : audio.pause());

  sampleSound().then(sound => { view.sound = sound; view.draw(); }).catch(error => console.warn(error));
  let lecture;
  try { lecture = await sample(); } catch (error) { toast(error.message); return; }
  view.tell(lecture);
  const clear = () => { const b = $('.hero h1').getBoundingClientRect(), wide = innerWidth > 860; view.keepout = [0, b.top + scrollY - 20, wide ? b.left + 640 + b.width * .02 : innerWidth, innerHeight]; };
  clear();
  addEventListener('resize', clear);
  view.draw();
  const lights = p => ({ onpointerenter: () => { view.range = p && [p.start, p.end]; }, onpointerleave: () => { view.range = null; }, onfocus: () => { view.range = [p.start, p.end]; }, onblur: () => { view.range = null; } });
  const picks = lecture.notes.chapters.slice(0, 3).map((c, i) => ({ title: c.title, tint: TINTS[i], p: c.points.at(-1) }));
  $('[data-points]').replaceChildren(...picks.map(({ title, tint, p }) => h('section', { style: { '--tint': tint } }, h('h3', {}, title), h('button', { class: 'point', 'data-from': p.start, 'data-to': p.end, ...lights(p), onclick: () => play(p.start, p.end) }, h('span', { class: 'at' }, clock(p.start)), h('span', {}, p.text)))));

  const field = h('input', { type: 'text', maxlength: 300, 'aria-label': 'Ask the sample lecture', placeholder: 'What does the hippocampus do?' }), button = h('button', { class: 'btn main' }, 'Ask'), reply = h('div', { class: 'reply', 'aria-live': 'polite' });
  const ask = async question => {
    if (!question.trim() || button.disabled) return;
    field.value = question;
    button.disabled = true;
    try {
      const data = await api('/demo/ask', { method: 'POST', body: { question } });
      answer = data.answer ? data.sources.map(s => s.start) : []; onscroll(); // the answer's moments light up as a constellation
      reply.replaceChildren(h('p', { class: 'answer' }, data.answer || 'The lecture doesn’t clearly answer that.'),
        data.sources.length ? h('div', { class: 'sources' }, data.answer ? 'Said at' : 'Closest moments', data.sources.map(s => h('button', { class: 'src', title: s.text, onclick: () => play(s.start, s.end) }, clock(s.start)))) : '');
    } catch (error) { reply.replaceChildren(h('p', { class: 'problem' }, error.message)); } finally { button.disabled = false; }
  };
  $('[data-ask]').replaceChildren(h('form', { class: 'ask', onsubmit: e => { e.preventDefault(); ask(field.value || field.placeholder); } }, field, button),
    h('div', { class: 'suggest' }, ['What is consolidation?', 'What is interleaving?', 'Who won the World Cup?'].map(q => h('button', { class: 'src', type: 'button', onclick: () => ask(q) }, q))), reply);
  // Show what an answer looks like before anyone has to type.
  new IntersectionObserver(([e], self) => { if (e.isIntersecting) { self.disconnect(); if (!field.value) ask('What is consolidation?'); } }, { threshold: .4 }).observe($('[data-ask]'));
}

/* Memory as light: the textbook forgetting curve, with and without reviews after 1, 3, 7 and 16 days. */
function dial(show) {
  const slider = $('#days'), out = $('#day-text'), buttons = $$('[data-review]'), REVIEWS = [1, 4, 11, 27];
  let reviewing = false, touched = false;
  const draw = () => {
    const day = +slider.value, done = reviewing ? REVIEWS.filter(d => d <= day) : [], last = done.at(-1) || 0, left = Math.exp(-(day - last) / (6 * 2.6 ** done.length));
    out.textContent = !day ? 'The day of the lecture. Everything is bright.' : reviewing ? `Day ${day}. ${done.length === 1 ? 'Reviewed once' : `Reviewed ${done.length} times`}, and still lit.` : `Day ${day}. Never reviewed, and ${left > .5 ? 'fading' : left > .15 ? 'mostly dark' : 'nearly gone'}.`;
    slider.setAttribute('aria-valuetext', out.textContent);
    for (const b of buttons) b.setAttribute('aria-pressed', (b.dataset.review === 'yes') === reviewing);
    show(.07 + .98 * left);
  };
  slider.addEventListener('input', () => { touched = true; draw(); });
  for (const b of buttons) b.addEventListener('click', () => { touched = true; reviewing = b.dataset.review === 'yes'; if (!+slider.value) slider.value = 14; draw(); });
  draw();
  new IntersectionObserver(([e], self) => { // two weeks pass as you arrive
    if (!e.isIntersecting) return;
    self.disconnect();
    if (calm() || touched) return;
    const start = performance.now(), tick = now => { if (touched) return; const t = Math.min(1, (now - start) / 3600); slider.value = Math.round(14 * t); draw(); if (t < 1) requestAnimationFrame(tick); };
    setTimeout(() => requestAnimationFrame(tick), 500);
  }, { threshold: .9 }).observe(slider);
}

const form = $('[data-entry]');
form?.addEventListener('submit', async e => {
  e.preventDefault();
  const kind = form.dataset.entry, problem = $('.problem', form), button = $('button', form);
  problem.textContent = '';
  button.disabled = true;
  try {
    const data = await api(`/account/${kind}`, { method: 'POST', body: Object.fromEntries(new FormData(form)) });
    const next = new URLSearchParams(location.search).get('next') || '';
    const target = /^\/app(\/[\w/-]*)?$/.test(next) ? next : '/app';
    if (!data?.recovery) { location.href = target; return; }
    const copy = h('button', { class: 'btn line', onclick: async () => { try { await navigator.clipboard.writeText(data.recovery); toast('Copied'); } catch { toast('Copying isn’t available here. Select the code instead.'); } } }, 'Copy code');
    const title = h('h1', { tabindex: -1 }, 'Save your recovery code');
    $('.entry-form').replaceChildren(title, h('p', {}, 'If you forget your password, this is the only way back in. It won’t be shown again.'), h('p', { class: 'code' }, data.recovery),
      h('div', { class: 'row' }, h('a', { class: 'btn main', href: target }, 'I’ve saved it'), copy));
    title.focus();
  } catch (error) { problem.textContent = error.message; button.disabled = false; }
});

$('#help-q')?.addEventListener('input', e => {
  const words = e.target.value.toLowerCase().split(/\s+/).filter(Boolean);
  let any = false;
  for (const section of $$('.help section')) {
    let shown = 0;
    for (const d of $$('details', section)) { d.hidden = !words.every(w => d.textContent.toLowerCase().includes(w)); shown += !d.hidden; }
    section.hidden = !shown;
    any ||= shown > 0;
  }
  $('#help-none').hidden = any;
});
