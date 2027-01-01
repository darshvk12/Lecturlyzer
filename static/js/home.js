// The home page: a seat in the back row, a board that writes what it hears, and one that fades.
import { h, api, calm, clock, toast, icon } from './lib.js';
import { CHALK, INKS, TINTS, W, H, chalk, clean, layout, lectureBoard, line, slateReady, write, board, say } from './chalk.js';
import { Hall } from './hall.js';
import { Script, sideBoards } from './script.js';

const $ = q => document.querySelector(q), $$ = q => [...document.querySelectorAll(q)];
export async function home(sample) {
  const audio = new Audio('/static/sample/why-we-forget.mp3');
  audio.preload = 'none';
  let until = null, lecture = null, script = null, at = 0, page = -1, kept = {}, written = calm() ? 1 : 0, small = 0;
  const title = $('.seat h1').textContent, head = layout(title, 128, W - 150, { align: 'center', lead: 1.24 });

  const headline = part => {
    const ctx = hall.ctx;
    clean(ctx, W, H);
    head.words.forEach((w, i) => { const k = part * head.words.length - i; if (k > 0) write(ctx, { ...w, x: w.x + 75, y: w.y + (H - head.height) / 2 - 8 }, CHALK, Math.min(1, k), 1.08); });
    if (part === 1) line(ctx, [[300, 440], [724, 432]], TINTS[0], 6);
    hall.dirty();
  };
  const tick = dt => {
    if (audio.paused) {
      if (written >= 1 || !ready) return false;
      begun ??= performance.now();
      written = Math.min(1, (performance.now() - begun) / 2400);
      headline(written);
      return written < 1;
    }
    const real = audio.currentTime, guess = at + dt;
    at = Math.abs(real - guess) > .12 ? real : guess + (real - guess) * .1;
    if (until != null && real >= until) audio.pause();
    if ((small += dt) > .03) { small = 0; draw(); }
    return true;
  };
  const hall = new Hall({ near: 0, tick, pick: () => audio.paused ? play(audio.currentTime || 0) : audio.pause(), label: `A lecture hall seen from the back row. On the board: ${title}` });
  let ready = false, begun;
  $('#hall').append(hall.view);
  slateReady.then(() => { ready = true; headline(written); });

  /* the second board shows the same words, flat and close up */
  const near = $('#board'), close = { kept: {} };
  near.width = W * 1.5; near.height = H * 1.5;
  const ctx = near.getContext('2d', { willReadFrequently: true });
  ctx.scale(1.5, 1.5);
  let seen = false, marked = null;
  const flat = t => { if (script) { const i = script.pageAt(t); script.draw(ctx, i, t, close.kept); if (marked) script.ring(ctx, i, marked); } };
  new IntersectionObserver(e => { seen = e.at(-1).isIntersecting; if (seen) flat(at || 26); }).observe(near);

  function draw() {
    $('#hud-time').textContent = clock(at);
    for (const b of $$('.lines .point')) b.classList.toggle('playing', at >= b.dataset.from - .05 && at < +b.dataset.to);
    if (!script) return;
    if (scrollY < innerHeight) {
      const next = script.pageAt(at);
      if (next !== page) { hall.next(); page = next; kept = {}; }
      script.draw(hall.ctx, page, at, kept);
      hall.dirty();
    }
    if (seen) flat(at);
  }
  const play = (from, to = null) => {
    if (from != null) { at = from; audio.currentTime = from; }
    until = to; marked = null;
    audio.play().catch(e => e.name !== 'AbortError' && toast('This recording can’t be played in your browser.'));
  };
  const onscroll = () => hall.aim(audio.paused ? Math.min(.6, scrollY / innerHeight) : 1);
  addEventListener('scroll', onscroll, { passive: true });
  const face = () => {
    $('#hud').hidden = audio.paused && !audio.currentTime;
    $('#hud-play').replaceChildren(icon(audio.paused ? 'play' : 'pause'));
    $('#hud-play').setAttribute('aria-label', audio.paused ? 'Play' : 'Pause');
    document.body.classList.toggle('flying', !audio.paused);
    onscroll();
    if (audio.paused) for (const b of $$('.point.playing')) b.classList.remove('playing');
    hall.wake();
  };
  audio.addEventListener('play', face); audio.addEventListener('pause', face);
  $('#fly').addEventListener('click', () => play(audio.currentTime || 0));
  $('#hud-play').addEventListener('click', () => audio.paused ? play() : audio.pause());

  try { lecture = await sample(); } catch (error) { toast(error.message); return; }
  await slateReady;
  script = new Script(lecture);
  sideBoards(hall, lecture);
  if (seen) flat(26);

  /* chapters: each on its own board */
  $$('[data-chapter]').forEach((canvas, i) => {
    const c = lecture.notes.chapters[i], words = lecture.notes.terms.filter(t => t.at.some(x => x >= c.start && x < c.end)).slice(0, 4);
    board(canvas, 480, 400, g => { const tall = say(g, c.title, 30, 26, 46, TINTS[i], { width: 420, lead: 1.14 }); line(g, [[30, 36 + tall], [300, 32 + tall]], TINTS[i], 4); words.forEach((t, k) => say(g, t.name, 34, 62 + tall + k * 50, 34, CHALK, { width: 900 })); }, { time: 1300 + i * 250, stick: true });
  });

  /* notes that lead back to their place on the board */
  const show = p => ({ onpointerenter: () => audio.paused && mark(p), onfocus: () => audio.paused && mark(p) });
  const mark = p => { const last = script.pages[script.pageAt(p.start + .05)].words.at(-1); marked = [p.start + .05]; flat(Math.min(p.end, last.start + last.time)); };
  $('[data-points]').replaceChildren(...lecture.notes.chapters.slice(0, 3).map((c, i) => { const p = c.points.at(-1); return h('section', { style: { '--tint': INKS[i] } }, h('h3', {}, c.title), h('button', { class: 'point', 'data-from': p.start, 'data-to': p.end, ...show(p), onclick: () => play(p.start, p.end) }, h('span', { class: 'at' }, clock(p.start)), h('span', {}, p.text))); }));

  const field = h('input', { type: 'text', maxlength: 300, 'aria-label': 'Ask the sample lecture', placeholder: 'What does the hippocampus do?' }), button = h('button', { class: 'btn main' }, 'Ask'), reply = h('div', { class: 'reply', 'aria-live': 'polite' });
  const ask = async question => {
    if (!question.trim() || button.disabled) return;
    field.value = question;
    button.disabled = true;
    try {
      const data = await api('/demo/ask', { method: 'POST', body: { question } }), answer = h('p', { class: 'answer' }, data.answer || 'The lecture doesn’t clearly answer that.');
      reply.replaceChildren(answer, data.sources.length ? h('div', { class: 'sources' }, data.answer ? 'Said at' : 'Closest moments', data.sources.map(s => h('button', { class: 'src', title: s.text, onclick: () => play(s.start, s.end) }, clock(s.start)))) : '');
      chalk(answer);
    } catch (error) { reply.replaceChildren(h('p', { class: 'problem' }, error.message)); } finally { button.disabled = false; }
  };
  $('[data-ask]').replaceChildren(h('form', { class: 'ask', onsubmit: e => { e.preventDefault(); ask(field.value || field.placeholder); } }, field, button),
    h('div', { class: 'suggest' }, ['What is consolidation?', 'What is interleaving?', 'Who won the World Cup?'].map(q => h('button', { class: 'link', type: 'button', onclick: () => ask(q) }, q))), reply);
  // Show what an answer looks like before anyone has to type.
  new IntersectionObserver(([e], self) => { if (e.isIntersecting) { self.disconnect(); if (!field.value) ask('What is consolidation?'); } }, { threshold: .4 }).observe($('[data-ask]'));

  const fading = { id: 'sample', title: lecture.title, terms: lecture.notes.terms.slice(0, 4).map(t => t.name), cards: 100, due: 0 }, canvas = $('#fading');
  lectureBoard(canvas, fading);
  let waiting = 0;
  dial(left => { const due = Math.round((1 - left) * 100); if (due === fading.due) return; fading.due = due; waiting ||= requestAnimationFrame(() => { waiting = 0; canvas.redraw(); }); });
}

/* Memory as chalk: the textbook forgetting curve, with and without reviews after 1, 3, 7 and 16 days. */
function dial(show) {
  const slider = $('#days'), out = $('#day-text'), buttons = $$('[data-review]'), REVIEWS = [1, 4, 11, 27];
  let reviewing = false, touched = false;
  const draw = () => {
    const day = +slider.value, done = reviewing ? REVIEWS.filter(d => d <= day) : [], last = done.at(-1) || 0, left = Math.exp(-(day - last) / (6 * 2.6 ** done.length));
    out.textContent = !day ? 'The day of the lecture. It’s all still there.' : reviewing ? `Day ${day}. ${done.length === 1 ? 'Reviewed once' : `Reviewed ${done.length} times`}, and ${left > .7 ? 'still there' : 'due again soon'}.` : `Day ${day}. Never reviewed, and ${left > .5 ? 'fading' : left > .15 ? 'mostly gone' : 'nearly all gone'}.`;
    slider.setAttribute('aria-valuetext', out.textContent);
    for (const b of buttons) b.setAttribute('aria-pressed', (b.dataset.review === 'yes') === reviewing);
    show(left);
  };
  slider.addEventListener('input', () => { touched = true; draw(); });
  for (const b of buttons) b.addEventListener('click', () => { touched = true; reviewing = b.dataset.review === 'yes'; if (!+slider.value) slider.value = 14; draw(); });
  draw();
  new IntersectionObserver(([e], self) => { // a week passes as you arrive
    if (!e.isIntersecting) return;
    self.disconnect();
    if (calm() || touched) return;
    const start = performance.now(), tick = now => { if (touched) return; const t = Math.min(1, (now - start) / 2800); slider.value = Math.round(7 * t); draw(); if (t < 1) requestAnimationFrame(tick); };
    setTimeout(() => requestAnimationFrame(tick), 500);
  }, { threshold: .9 }).observe(slider);
}
