// The study workspace: player, notes, transcript, cards, quiz, bookmarks and questions for one lecture.
import { h, api, toast, clock, cap, plural, icon } from './lib.js';
import { Player } from './player.js';
import { INKS, chalk } from './chalk.js';
import { slide } from './motion.js';
import { cardDeck } from './cards.js';

export function study(root, lecture, { demo = false, prefs = {}, heading = null } = {}) {
  const base = demo ? '/demo' : `/lectures/${lecture.id}`;
  const query = new URLSearchParams(location.search), jump = parseFloat(query.get('t'));
  const player = new Player({
    lecture, audio: demo ? '/static/sample/why-we-forget.mp3' : `/api${base}/audio`,
    spectrogram: demo ? '/static/sample/demo.spec' : `/api${base}/spectrogram`,
    speed: prefs.speed || 1, start: jump >= 0 ? jump : lecture.position && lecture.position < lecture.duration - 5 ? lecture.position : 0,
  });
  const cleanups = [() => player.destroy()];
  const { duration } = lecture;

  // Anything tied to a moment: pointing at it marks the overview, pressing it plays just that part.
  const moment = (from, to) => ({
    'data-from': from, 'data-to': to, onclick: () => player.play(from, to),
    onpointerenter: () => player.point(from, to), onpointerleave: () => player.point(null),
    onfocus: () => player.point(from, to), onblur: () => player.point(null),
  });
  const point = p => h('button', { class: 'point', ...moment(p.start, p.end) }, h('span', { class: 'at' }, clock(p.start)), h('span', {}, p.text));
  const hear = at => {
    const s = lecture.sentences[player.sentenceAt(at + .1)];
    return h('button', { class: 'src', ...moment(s.start, s.end) }, `Hear it at ${clock(at)}`);
  };

  /* notes */
  const notesPanel = h('div', { class: 'notes' });
  function drawNotes() {
    const n = lecture.notes;
    notesPanel.replaceChildren(
      lecture.stale ? h('div', { class: 'notice' }, h('p', {}, 'You’ve corrected the transcript since these notes were made.'),
        h('button', { class: 'btn main small', onclick: rebuild }, 'Update the notes')) : '',
      h('section', { class: 'abstract' }, h('h2', {}, 'In short'), n.overview.map(point)),
      ...n.chapters.map((c, i) => h('section', { class: 'chapter', id: `chapter-${i}`, style: { '--tint': INKS[i % INKS.length] } },
        h('header', {}, h('h2', {}, c.title), h('button', { class: 'src', onclick: () => player.play(c.start) }, `Play from ${clock(c.start)}`)),
        c.points.map(point))),
      h('p', { class: 'colophon' }, n.written_by === 'model'
        ? 'A language model wrote these notes from the transcript. Press any line to check it against the recording.'
        : 'These are the lecturer’s own words, chosen from the transcript. Speech recognition makes mistakes, so press any line to check it.'));
  }
  async function rebuild(e) {
    e.target.disabled = true;
    try {
      await api(`${base}/rebuild`, { method: 'POST' });
      const wait = async () => {
        const state = await api(`${base}/progress?after=1000000`);
        if (state.status === 'failed') throw new Error(state.error);
        if (state.status !== 'ready') { await new Promise(r => setTimeout(r, 700)); return wait(); }
      };
      await wait();
      location.reload();
    } catch (error) { toast(error.message); e.target.disabled = false; }
  }

  /* transcript */
  const found = h('span', { class: 'found', role: 'status' }), paragraphs = h('div', { class: 'paragraphs' });
  const search = h('input', { type: 'search', placeholder: 'Find in the transcript', 'aria-label': 'Find in the transcript', oninput: () => drawTranscript(true) });
  let editing = false;
  const editButton = h('button', { class: 'btn line small', 'aria-pressed': 'false', onclick: () => {
    editing = !editing;
    editButton.setAttribute('aria-pressed', editing);
    editButton.textContent = editing ? 'Finish correcting' : 'Correct mistakes';
    transcriptPanel.classList.toggle('editing', editing);
    drawTranscript();
  } }, 'Correct mistakes');
  function drawTranscript(pin = false) {
    const q = search.value.trim().toLowerCase(), pins = [];
    paragraphs.replaceChildren(...lecture.notes.chapters.map((c, i) => {
      const body = h('p', {});
      for (const s of lecture.sentences.slice(c.first, c.last + 1)) {
        const span = editing
          ? h('span', { class: 'sentence', contenteditable: 'plaintext-only', spellcheck: 'true', role: 'textbox', 'aria-label': `Sentence at ${clock(s.start)}`,
            onfocus: () => player.point(s.start, s.end), onblur: e => { player.point(null); save(s, e.target); },
            onkeydown: e => { e.stopPropagation(); if (e.key === 'Enter') { e.preventDefault(); e.target.blur(); } if (e.key === 'Escape') { e.target.textContent = s.text; e.target.blur(); } } })
          : h('span', { class: 'sentence', role: 'button', tabindex: 0, ...moment(s.start, s.end), onclick: () => getSelection().isCollapsed && player.play(s.start),
            onkeydown: e => { if (e.key === 'Enter') player.play(s.start); } });
        let rest = s.text, at;
        while (q && !editing && (at = rest.toLowerCase().indexOf(q)) >= 0) {
          span.append(rest.slice(0, at), h('mark', {}, rest.slice(at, at + q.length)));
          rest = rest.slice(at + q.length);
          pins.push(s.start);
        }
        span.append(rest);
        body.append(span, ' ');
      }
      return h('section', { class: 'passage', style: { '--tint': INKS[i % INKS.length] } }, h('div', {}, h('button', { class: 'src', onclick: () => player.play(c.start) }, clock(c.start)), h('h3', {}, c.title)), body);
    }));
    found.textContent = q && !editing ? plural(pins.length, 'match', 'matches') : '';
    if (pin) { choose(null); player.pin(pins); }
  }
  async function save(sentence, el) {
    const text = el.textContent.trim().replace(/\s+/g, ' ');
    if (!text || text === sentence.text) { el.textContent = sentence.text; return; }
    try {
      const data = await api(`${base}/sentences/${sentence.i}`, { method: 'PUT', body: { text } });
      lecture.sentences = data.sentences;
      lecture.notes = data.notes;
      lecture.stale = true;
      player.layout();
      player.draw();
      const typing = paragraphs.contains(document.activeElement);
      if (!typing || data.sentences[sentence.i]?.text !== text) drawTranscript(); else sentence.text = text;
      drawNotes();
      toast('Correction saved');
    } catch (error) { el.textContent = sentence.text; toast(error.message); }
  }
  const transcriptPanel = h('div', { class: 'transcript' }, h('div', { class: 'tools' }, search, found, demo ? null : editButton),
    h('p', { class: 'edit-help' }, 'Click a sentence, fix it, then press Enter. The timing stays in place.'), paragraphs);

  /* bookmarks */
  const bookPanel = h('div', { class: 'bookmarks' });
  function drawBookmarks() {
    bookPanel.replaceChildren(h('h2', {}, 'My notes'),
      lecture.bookmarks.length ? h('ul', {}, lecture.bookmarks.map(b => h('li', {}, h('button', { class: 'src', onclick: () => player.play(b.at) }, clock(b.at)), h('p', {}, b.text),
        h('button', { class: 'link', onclick: async () => {
          try {
            await api(`${base}/bookmarks/${b.id}`, { method: 'DELETE' });
            lecture.bookmarks = lecture.bookmarks.filter(x => x !== b);
            drawBookmarks();
          } catch (error) { toast(error.message); }
        } }, 'Delete'))))
        : h('p', { class: 'soft' }, demo ? 'In your own account you can pin a thought to any second of a lecture, and it exports with your notes.'
          : 'Pin a thought to any second of the lecture with the pin button in the player. It exports with your notes.'));
  }
  const noteField = h('textarea', { rows: 3, maxlength: 1000, 'aria-label': 'Your note' });
  const noteTime = h('b', {});
  let noteAt = 0;
  const noteForm = h('form', { class: 'note-form', hidden: true, onsubmit: async e => {
    e.preventDefault();
    try {
      const saved = await api(`${base}/bookmarks`, { method: 'POST', body: { at: noteAt, text: noteField.value } });
      lecture.bookmarks = [...lecture.bookmarks, saved].sort((a, b) => a.at - b.at);
      noteField.value = '';
      noteForm.hidden = true;
      drawBookmarks();
      toast(`Noted at ${clock(noteAt)}`);
    } catch (error) { toast(error.message); }
  } }, h('p', {}, 'Your note at ', noteTime), noteField, h('div', { class: 'row' }, h('button', { class: 'btn main small' }, 'Save note'),
    h('button', { class: 'btn line small', type: 'button', onclick: () => { noteForm.hidden = true; } }, 'Cancel')));
  if (!demo) player.grow.after(h('button', { class: 'tool', 'aria-label': 'Note this moment', title: 'Note this moment', onclick: () => {
    player.audio.pause();
    noteAt = Math.round(player.at * 10) / 10;
    noteTime.textContent = clock(noteAt);
    noteForm.hidden = false;
    noteField.focus({ preventScroll: true });
  } }, icon('note')));

  /* flashcards */
  const cardsPanel = h('div', { class: 'practice' }), badge = h('span', { class: 'badge' });
  const isDue = c => (lecture.states[c.id]?.due ?? 0) <= Date.now() / 1000;
  const showBadge = () => { const n = lecture.notes.cards.filter(isDue).length; badge.textContent = n || ''; badge.title = `${n} to review`; };
  let deck;
  function startCards(all = false) {
    deck = cardDeck(cardsPanel, all ? lecture.notes.cards : lecture.notes.cards.filter(isDue), {
      hear: c => hear(c.at),
      grade: async (card, knew) => {
        if (demo) lecture.states[card.id] = { due: knew ? Date.now() / 1000 + 86400 : 0 };
        else lecture.states[card.id] = await api(`${base}/cards/${card.id}`, { method: 'POST', body: { knew } });
        showBadge();
      },
      finish: () => {
        const next = Math.min(...lecture.notes.cards.map(c => lecture.states[c.id]?.due ?? Infinity));
        return lecture.notes.cards.length
          ? [h('h2', {}, 'Nothing left to review today'), h('p', {}, `The next card returns on ${new Date(next * 1000).toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' })}.`),
            h('button', { class: 'btn line', onclick: () => startCards(true) }, 'Go through them anyway')]
          : [h('h2', {}, 'No flashcards for this lecture'), h('p', {}, 'It was too short to find definitions or repeated terms.')];
      },
    });
    showBadge();
  }

  /* quiz */
  const quizPanel = h('div', { class: 'practice' });
  let at = 0, right = 0;
  function drawQuiz(picked = null) {
    const quiz = lecture.notes.quiz, q = quiz[at], done = picked != null;
    if (!q) {
      quizPanel.replaceChildren(h('div', { class: 'finish' }, quiz.length
        ? [h('h2', {}, `You got ${right} of ${quiz.length}`), h('p', {}, right === quiz.length ? 'Come back in a few days to see if it lasts.' : 'The flashcards cover the same ground. Work through those, then try again.'),
          h('button', { class: 'btn main', onclick: () => { at = right = 0; drawQuiz(); } }, 'Take it again')]
        : [h('h2', {}, 'No quiz for this lecture'), h('p', {}, 'It didn’t repeat enough distinct terms to build fair questions.')]));
      return;
    }
    quizPanel.replaceChildren(h('p', { class: 'left' }, `Question ${at + 1} of ${quiz.length}`), h('h2', {}, q.prompt),
      h('div', { class: 'options' }, q.options.map((o, i) => h('button', { class: done ? (i === q.answer ? 'right' : i === picked ? 'wrong' : 'off') : null, disabled: done,
        onclick: () => { if (i === q.answer) right++; drawQuiz(i); quizPanel.querySelector('.next').focus({ preventScroll: true }); } }, cap(o)))),
      done ? h('div', { class: 'row' }, h('strong', { role: 'status' }, picked === q.answer ? 'Correct.' : `The answer is ${q.options[q.answer]}.`),
        h('button', { class: 'btn main next', onclick: () => { at++; drawQuiz(); } }, at + 1 < quiz.length ? 'Next question' : 'See your score'), hear(q.at)) : '');
  }

  /* further reading */
  const morePanel = h('div', { class: 'further' });
  async function loadMore() {
    if (morePanel.childElementCount) return;
    morePanel.replaceChildren(h('p', { class: 'soft' }, 'Loading'));
    try {
      const data = await api(`${base}/resources`), out = { target: '_blank', rel: 'noopener noreferrer' };
      morePanel.replaceChildren(h('h2', {}, 'Read and watch further'),
        h('p', { class: 'soft' }, data.note || (data.has_key ? 'The ideas this lecture kept returning to, explained elsewhere.' : 'The ideas this lecture kept returning to, explained elsewhere. Add a YouTube API key to see videos here.')),
        h('dl', {}, data.topics.map(t => h('div', {}, h('dt', {}, cap(t.topic)), h('dd', {},
          t.videos.length ? h('div', { class: 'videos' }, t.videos.map(v => h('a', { href: v.url, ...out }, h('img', { src: v.thumbnail, alt: '', loading: 'lazy' }), h('strong', {}, v.title), h('span', {}, v.channel)))) : null,
          t.links.map(l => h('a', { class: 'link', href: l.url, ...out }, l.site)))))));
    } catch (error) { morePanel.replaceChildren(); toast(error.message); }
  }

  /* ask */
  const field = h('input', { type: 'text', maxlength: 500, placeholder: 'What would you like to know?', 'aria-label': 'Ask about this lecture' });
  const send = h('button', { class: 'btn main' }, 'Ask'), thread = h('div', { class: 'thread', 'aria-live': 'polite' });
  async function ask(question) {
    question = question.trim();
    if (!question || send.disabled) return;
    field.value = '';
    send.disabled = true;
    const reply = h('div', {}, h('p', { class: 'soft' }, 'Searching the lecture'));
    thread.prepend(h('article', {}, h('h3', {}, question), reply));
    try {
      const data = await api(`${base}/ask`, { method: 'POST', body: { question } });
      const sources = data.sources.map(s => h('button', { class: 'src', title: s.text, ...moment(s.start, s.end) }, clock(s.start)));
      reply.replaceChildren(h('p', { class: 'answer' }, data.answer || 'The lecture doesn’t clearly answer that.'),
        sources.length ? h('div', { class: 'sources' }, data.answer ? 'Said at' : 'Closest moments', sources) : '');
      if (data.answer) { choose(null); player.pin(data.sources.map(s => s.start)); }
    } catch (error) { reply.replaceChildren(h('p', { class: 'problem' }, error.message)); }
    finally { send.disabled = false; }
  }
  let chosen = null;
  const terms = lecture.notes.terms.map(t => h('button', { 'aria-pressed': 'false', onclick: () => choose(chosen === t ? null : t) }, h('span', {}, t.name), h('span', {}, t.count)));
  function choose(term) {
    chosen = term;
    terms.forEach((b, i) => b.setAttribute('aria-pressed', lecture.notes.terms[i] === term));
    player.pin(term ? term.at : []);
  }
  const rail = h('aside', { class: 'rail' },
    h('section', { class: 'slate' }, chalk(h('h2', {}, 'Ask this lecture')), h('form', { class: 'ask', onsubmit: e => { e.preventDefault(); ask(field.value); } }, field, send),
      h('div', { class: 'suggest' }, lecture.notes.questions.slice(0, 3).map(q => h('button', { class: 'link', onclick: () => ask(q) }, q))), thread),
    terms.length ? h('section', { class: 'sheet-of-paper' }, h('h2', {}, 'Index of terms'), h('p', { class: 'soft' }, 'Choose a term to mark every mention on the timeline. It’s ringed on the board as the lecture plays.'), h('div', { class: 'terms' }, terms)) : null);

  /* page */
  const TABS = [['notes', 'Notes', notesPanel], ['ask', 'Ask', null], ['transcript', 'Transcript', transcriptPanel], ['cards', 'Flashcards', cardsPanel], ['quiz', 'Quiz', quizPanel],
    ['mine', 'My notes', bookPanel], ['more', 'Further reading', morePanel]];
  const panel = h('div', { class: 'panel', role: 'tabpanel' });
  const tabs = h('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Study tools' }, TABS.map(([id, name]) => h('button', { role: 'tab', 'data-tab': id, onclick: () => open(id), onkeydown: e => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!step) return;
    e.preventDefault(); e.stopPropagation();
    const shown = [...tabs.children].filter(b => b.offsetParent), next = shown[(shown.indexOf(e.currentTarget) + step + shown.length) % shown.length];
    next.click(); next.focus();
  } }, name, id === 'cards' ? badge : null)));
  function open(id) {
    const was = tabs.querySelector('[aria-selected=true]');
    layout.dataset.tab = id;
    for (const b of tabs.children) { b.setAttribute('aria-selected', b.dataset.tab === id); b.tabIndex = b.dataset.tab === id ? 0 : -1; }
    slide(was, tabs.querySelector(`[data-tab=${id}]`), '::after');
    tabs.scrollTo({ left: tabs.querySelector(`[data-tab=${id}]`).offsetLeft - tabs.offsetLeft - 50, behavior: 'smooth' });
    const target = TABS.find(t => t[0] === id)[2];
    if (target) panel.replaceChildren(target);
    if (id === 'more') loadMore();
    if (id === 'cards') startCards();
    mark(player.at, true);
  }
  const layout = h('div', { class: 'study-grid' }, h('div', { class: 'study-main' }, tabs, panel), rail);

  let last = -1, follow = true;
  function mark(t, force) {
    const i = player.sentenceAt(t);
    if (i === last && !force) return;
    last = i;
    for (const el of panel.querySelectorAll('.playing')) el.classList.remove('playing');
    if (t < .1) return;
    const start = lecture.sentences[i].start + .05;
    for (const el of panel.querySelectorAll('[data-from]')) if (+el.dataset.from <= start && +el.dataset.to >= start) el.classList.add('playing');
    if (player.playing && follow && scrollY > innerHeight * .6) panel.querySelector('.sentence.playing')?.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }
  let savedAt = lecture.position || 0;
  const keep = () => {
    if (demo || Math.abs(player.at - savedAt) < 3) return;
    savedAt = player.at;
    fetch(`/api${base}`, { method: 'PATCH', keepalive: true, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ position: Math.round(savedAt) }) }).catch(() => {});
  };
  player.on((t, kind) => { mark(t); if (kind === 'pause' || (kind === 'time' && Math.abs(t - savedAt) > 20)) keep(); if (kind === 'seek') follow = true; });
  const away = () => { follow = false; }, leaving = () => keep();
  addEventListener('wheel', away, { passive: true });
  addEventListener('touchmove', away, { passive: true });
  addEventListener('pagehide', leaving);
  const keys = e => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest('input, textarea, select, [contenteditable], summary')) return;
    if (e.key === ' ' && !e.target.closest('button, a')) { e.preventDefault(); player.toggle(); }
    else if (e.key === 'f') player.cinema();
    else if (e.key === 'ArrowLeft') player.seek(player.at - 5);
    else if (e.key === 'ArrowRight') player.seek(player.at + 5);
    else if (e.key === '/') { e.preventDefault(); if (!field.offsetParent) open('ask'); field.focus(); }
    else if (layout.dataset.tab === 'cards') deck?.key(e.key);
  };
  document.addEventListener('keydown', keys);
  cleanups.unshift(() => {
    keep();
    removeEventListener('wheel', away); removeEventListener('touchmove', away); removeEventListener('pagehide', leaving);
    document.removeEventListener('keydown', keys);
  });

  root.replaceChildren(player.el, noteForm, h('div', { class: 'study-sheet' }, heading || h('header', { class: 'lecture-head' }, h('h1', {}, lecture.title)), layout));
  drawNotes(); drawTranscript(); drawBookmarks(); drawQuiz(); showBadge(); open('notes');
  return () => cleanups.forEach(fn => fn());
}
