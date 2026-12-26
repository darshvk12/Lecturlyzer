import { HOSTED, h, api, upload, toast, duration, clock, plural, day, cap, icon, fillIcons } from './lib.js';
import { study } from './study.js';
import { cardDeck } from './cards.js';
import { record } from './recorder.js';
import { Sound } from './world.js';
import { Backdrop } from './flight.js';
import { lectureCover, lectureSound, faded, sceneCover, sampleSound } from './covers.js';

const root = document.getElementById('view');
const MOST = HOSTED ? 25 : 500; // MB
let me, leave = null, visit = 0;

// One galaxy hangs behind the whole app. Every place looks at it from somewhere else.
const VIEWS = {
  home: { hour: 0, tilt: .8, dist: 17, offX: .32, offY: .1 }, library: { hour: .34, tilt: .3, dist: 22, offX: .3, offY: .5 }, add: { hour: .1, tilt: .9, dist: 17, offX: .36, offY: 0, rise: .3 },
  review: { hour: .62, tilt: 1.35, dist: 19, offX: 0, offY: 0 }, planner: { hour: .8, tilt: .5, dist: 21, offX: .4, offY: .4 }, search: { hour: 1, tilt: .16, dist: 16, offX: .1, offY: .1 }, settings: { hour: .34, tilt: 1.1, dist: 24, offX: .5, offY: .45 },
};
const REST = { rise: 1, glow: 0, dive: 0, dim: 1, rest: 1, gas: .5, names: 0 };
const scene = new Backdrop({ look: { ...REST, ...VIEWS.home } });
document.getElementById('backdrop').append(scene.view);
let home = null;
sampleSound().then(sound => { home = sound; scene.sound ??= sound; scene.at = 20; scene.draw(); }).catch(error => console.warn(error));
fillIcons();

const ROUTES = [
  [/^\/app\/?$/, dashboard, 'home'], [/^\/app\/library$/, library, 'library'], [/^\/app\/add$/, addPage, 'add'],
  [/^\/app\/lecture\/(\w+)$/, lecturePage, 'library'], [/^\/app\/course\/(\w+)$/, library, 'library'], [/^\/app\/review$/, reviewPage, 'review'],
  [/^\/app\/search$/, searchPage, 'search'], [/^\/app\/planner$/, plannerPage, 'planner'], [/^\/app\/settings$/, settingsPage, 'settings'],
];
export function go(path) { history.pushState(null, '', path); route(); }

async function route() {
  leave?.();
  leave = null;
  const mine = ++visit, current = () => mine === visit;
  const [match, view, section] = ROUTES.map(([re, v, s]) => [location.pathname.match(re), v, s]).find(r => r[0]) || [null, missing, ''];
  for (const a of document.querySelectorAll('[data-section]')) a.dataset.section === section ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
  document.getElementById('account').open = false;
  document.body.classList.remove('in-lecture');
  scene.follow = null;
  if (section !== 'home' && scene.sound !== home) { scene.sound = home; scene.at = 20; }
  scene.aim({ ...REST, ...VIEWS[section] ?? VIEWS.settings }, mine === 1);
  scene.surge(9);
  scrollTo(0, 0);
  try {
    if (!me) {
      me = await api('/account');
      document.getElementById('who').textContent = me.name;
      document.querySelector('#account summary').textContent = me.name[0].toUpperCase();
    }
    const cleanup = await view(match?.[1], current);
    if (current()) leave = cleanup || null; else cleanup?.();
  } catch (error) {
    if (!current()) return;
    page('Something’s missing', null, h('p', { class: 'lede' }, error.message), h('div', { class: 'row' }, h('button', { class: 'btn main', onclick: route }, 'Try again'), h('a', { class: 'btn line', href: '/app/library' }, 'Go to your library')));
  }
}
function page(title, actions, ...content) { frame(title, actions, null, content); }
// The title and `front` stand in space; everything else is on the plain night below.
function frame(title, actions, front, content) {
  document.title = `${title} | Lecturyzer`;
  root.className = '';
  content = [content].flat(3).filter(Boolean);
  root.replaceChildren(h('header', { class: 'page-head' }, h('h1', {}, title), actions ? h('div', { class: 'row' }, actions) : null), ...(front ? [front].flat() : []), ...(content.length ? [h('div', { class: 'sheet' }, h('div', { class: 'inner' }, content))] : []));
}
function missing() { page('This page doesn’t exist', null, h('a', { class: 'btn main', href: '/app' }, 'Go to your desk')); }

document.addEventListener('click', e => {
  const link = e.target.closest('a[href^="/app"]');
  if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
  e.preventDefault();
  go(link.getAttribute('href'));
});
addEventListener('popstate', route);
document.addEventListener('click', e => { const menu = document.getElementById('account'); if (!menu.contains(e.target)) menu.open = false; });
document.getElementById('logout').addEventListener('click', async () => { try { await api('/account/logout', { method: 'POST' }); location.href = '/'; } catch (error) { toast(error.message); } });
document.getElementById('quick').addEventListener('submit', e => { e.preventDefault(); const q = new FormData(e.target).get('q').trim(); if (q) go(`/app/search?q=${encodeURIComponent(q)}`); });

/* ---------- shared pieces ---------- */
const STATE = { queued: 'Waiting its turn', preparing: 'Reading the audio', transcribing: 'Listening', analyzing: 'Writing notes', failed: 'Needs attention' };
const working = l => !['ready', 'failed'].includes(l.status);
const courseName = (courses, id) => courses.find(c => c.id === id)?.name;

function lectureWall(lectures, courses) {
  return h('ul', { class: 'wall' }, lectures.map(l => {
    const cover = h('canvas', { 'aria-hidden': 'true' }), course = courseName(courses, l.course_id);
    lectureCover(cover, l);
    return h('li', {}, h('a', { href: `/app/lecture/${l.id}`, class: working(l) ? 'busy' : '' }, cover,
      l.status === 'ready' ? (l.due ? h('span', { class: 'due' }, `${l.due} to review`) : null) : h('span', { class: `due ${l.status === 'failed' ? 'bad' : ''}` }, l.status === 'transcribing' ? `Listening, ${Math.round(l.progress * 100)}%` : STATE[l.status]),
      h('span', { class: 'plate' }, h('strong', {}, l.title), h('span', {}, l.status === 'failed' ? l.error : l.terms.length ? l.terms.map(cap).join(', ') : ''),
        h('small', {}, h('span', {}, duration(l.duration)), h('span', {}, new Date(l.created * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })), course ? h('span', {}, course) : null))));
  }));
}
function refreshWhileWorking(lectures, current) {
  if (!lectures.some(working)) return null;
  const timer = setInterval(async () => {
    if (document.hidden || document.activeElement?.closest('#view input, #view select')) return;
    clearInterval(timer);
    if (current()) route();
  }, 4000);
  return () => clearInterval(timer);
}
const empty = (title, text, ...actions) => h('div', { class: 'empty' }, h('h2', {}, title), h('p', {}, text), h('div', { class: 'row' }, actions));
const sampleButton = kind => h('button', { class: `btn ${kind}`, onclick: async e => {
  e.target.disabled = true;
  try { go(`/app/lecture/${(await api('/sample', { method: 'POST' })).id}`); } catch (error) { toast(error.message); e.target.disabled = false; }
} }, 'Use the sample lecture');

/* ---------- desk ---------- */
function forecastChart(days) {
  const top = Math.max(1, ...days.map(d => d.cards)), label = h('p', { class: 'chart-label', 'aria-hidden': 'true' });
  const rest = () => { label.textContent = 'Point at a day to see how many cards return'; };
  rest();
  return h('figure', { class: 'forecast' }, h('figcaption', {}, 'Cards returning over the next two weeks'),
    h('div', { class: 'bars', 'aria-hidden': 'true', onpointerleave: rest }, days.map((d, i) => h('div', { onpointerenter: () => { label.textContent = `${i ? day(d.date) : 'Today'}: ${plural(d.cards, 'card')}`; } },
      d.cards === top && d.cards ? h('b', {}, d.cards) : null, h('i', { style: { height: `${d.cards / top * 100}%` } }), h('span', {}, i ? new Date(`${d.date}T12:00`).getDate() : 'Today')))), label,
    h('table', { class: 'sr' }, h('caption', {}, 'Cards returning each day'), h('tbody', {}, days.map(d => h('tr', {}, h('th', { scope: 'row' }, day(d.date)), h('td', {}, d.cards))))));
}
async function dashboard(_, current) {
  const data = await api('/dashboard');
  if (!current()) return;
  const hour = new Date().getHours(), hello = hour < 12 ? 'Good morning' : hour < 18 ? 'Good afternoon' : 'Good evening';
  const { lectures, courses, week } = data, due = lectures.reduce((n, l) => n + l.due, 0);
  const title = `${hello}, ${me.name.split(' ')[0]}`;
  if (!lectures.length) {
    scene.aim({ rise: .3 });
    frame(title, null, h('section', { class: 'slab start' }, h('h2', {}, 'Your sky is empty'), h('p', {}, 'Each lecture you add becomes a galaxy. Add a recording, or use a four-minute sample about why we forget to see how it all fits together.'),
      h('div', { class: 'row' }, h('a', { class: 'btn main', href: '/app/add' }, 'Add a lecture'), sampleButton('line'))), []);
    return;
  }
  const resume = lectures.filter(l => l.status === 'ready').sort((a, b) => (b.opened || 0) - (a.opened || 0))[0];
  let place = null;
  if (resume) {
    // The galaxy behind the desk is the lecture you last opened, as bright as you remember it.
    lectureSound(resume).then(sound => { if (sound && current()) { scene.sound = sound; scene.aim({ dim: faded(resume.due, resume.cards) }); } }).catch(error => console.warn(error));
    place = h('a', { class: 'resume', href: `/app/lecture/${resume.id}` }, h('span', { class: 'go' }, icon('play')), h('span', { class: 'plate' }, h('span', {}, resume.position > 5 ? `Carry on from ${clock(resume.position)}` : 'Fly into it'), h('strong', {}, resume.title),
      h('progress', { max: resume.duration, value: resume.position, 'aria-label': 'Listened' })));
  }
  frame(title, null, h('div', { class: 'desk' }, h('section', { class: 'today' }, h('h2', {}, due ? `${plural(due, 'card is', 'cards are')} fading` : 'Everything you know is lit'),
    h('p', {}, week.answered ? `In the last 7 days you answered ${plural(week.answered, 'card')} and knew ${week.knew === week.answered ? (week.answered === 1 ? 'it' : 'all of them') : `${week.knew} of them`}.` : due ? 'Review them and the lecture lights up again. Cards you know come back later and later.' : 'New cards arrive with your next lecture.'),
    due ? h('a', { class: 'btn main', href: '/app/review' }, 'Start reviewing') : null), place), [
    forecastChart(data.forecast),
    h('section', {}, h('div', { class: 'block-head' }, h('h2', {}, 'Your lectures'), h('a', { class: 'link', href: '/app/library' }, 'See the whole library')), lectureWall(lectures.slice(0, 6), courses)),
    h('section', { class: 'block coming' }, h('h2', {}, 'Coming up'), data.sessions.length
      ? h('ol', {}, data.sessions.map(s => h('li', {}, h('time', { datetime: s.date, class: s.missed ? 'problem' : '' }, s.missed ? 'Overdue' : day(s.date)), h('a', { href: `/app/lecture/${s.lecture_id}` }, s.title), h('small', {}, `${s.pass}, ${s.course}`))))
      : h('p', { class: 'soft' }, 'Give a course an exam date and your study sessions appear here. ', h('a', { class: 'link', href: '/app/planner' }, 'Open the planner')))]);
  return refreshWhileWorking(lectures, current);
}

/* ---------- library and courses ---------- */
async function library(courseId, current) {
  const [all, courses] = await Promise.all([api('/lectures'), api('/courses')]);
  if (!current()) return;
  const course = courses.find(c => c.id === courseId);
  if (courseId && !course) throw new Error('That course doesn’t exist. It may have been deleted.');
  const lectures = course ? all.filter(l => l.course_id === course.id) : all;
  const filter = h('input', { type: 'search', placeholder: 'Filter by title or term', 'aria-label': 'Filter by title or term', oninput: () => draw() });
  const sort = h('select', { 'aria-label': 'Sort', onchange: () => draw() }, [['new', 'Newest first'], ['old', 'Oldest first'], ['title', 'Title, A to Z'], ['due', 'Most to review']].map(([v, t]) => h('option', { value: v }, t)));
  const list = h('div', {});
  function draw() {
    const q = filter.value.trim().toLowerCase();
    const shown = lectures.filter(l => !q || `${l.title} ${l.terms.join(' ')}`.toLowerCase().includes(q))
      .sort({ new: (a, b) => b.created - a.created, old: (a, b) => a.created - b.created, title: (a, b) => a.title.localeCompare(b.title), due: (a, b) => b.due - a.due }[sort.value]);
    list.replaceChildren(shown.length ? lectureWall(shown, courses) : h('p', { class: 'lede' }, `No lecture matches “${filter.value}”. To look inside the transcripts, `, h('a', { class: 'link', href: `/app/search?q=${encodeURIComponent(filter.value)}` }, 'search what was said'), '.'));
  }
  const actions = [course ? h('button', { class: 'btn line', onclick: () => editCourse(course) }, 'Edit course') : h('button', { class: 'btn line', onclick: () => editCourse() }, 'New course'),
    course ? h('a', { class: 'btn main', href: `/app/add?course=${course.id}` }, 'Add to this course') : null];
  page(course ? course.name : 'Library', actions,
    h('nav', { class: 'course-tabs', 'aria-label': 'Courses' }, h('a', { href: '/app/library', 'aria-current': course ? null : 'page' }, 'All lectures', h('span', {}, all.length)),
      courses.map(c => h('a', { href: `/app/course/${c.id}`, 'aria-current': c.id === courseId ? 'page' : null }, c.name, h('span', {}, all.filter(l => l.course_id === c.id).length)))),
    course?.exam_date ? h('p', { class: 'lede' }, `Exam on ${day(course.exam_date, { weekday: 'long', day: 'numeric', month: 'long' })}. `, h('a', { class: 'link', href: '/app/planner' }, 'See the study plan')) : null,
    lectures.length ? [h('div', { class: 'tools' }, filter, sort), list]
      : empty(course ? 'No lectures in this course yet' : 'Your library is empty', course ? 'Add a recording here, or open a lecture and choose this course from its menu.' : 'Recordings you add are kept here with their notes and flashcards.',
        h('a', { class: 'btn main', href: `/app/add${course ? `?course=${course.id}` : ''}` }, 'Add a lecture'), all.length ? null : sampleButton('line')));
  if (lectures.length) draw();
  return refreshWhileWorking(lectures, current);
}
function dialog(title, form) {
  const box = h('dialog', { 'aria-label': title, onclose: () => box.remove(), onclick: e => e.target === box && box.close() }, h('div', {}, h('h2', {}, title), form));
  document.body.append(box);
  box.showModal();
  return box;
}
function editCourse(course) {
  const problem = h('p', { class: 'problem', role: 'alert' });
  const form = h('form', { onsubmit: async e => {
    e.preventDefault();
    const { name, exam } = Object.fromEntries(new FormData(form));
    try {
      const id = course?.id || (await api('/courses', { method: 'POST', body: { name } })).id;
      if (course || exam) await api(`/courses/${id}`, { method: 'PATCH', body: exam === (course?.exam_date || '') ? { name } : { name, exam_date: exam } });
      box.close();
      go(location.pathname === '/app/planner' ? '/app/planner' : `/app/course/${id}`);
    } catch (error) { problem.textContent = error.message; }
  } }, h('div', { class: 'field' }, h('label', { for: 'c-name' }, 'Name'), h('input', { id: 'c-name', name: 'name', required: true, maxlength: 80, value: course?.name, placeholder: 'Cognitive psychology' })),
    h('div', { class: 'field' }, h('label', { for: 'c-exam' }, 'Exam date (optional)'), h('input', { id: 'c-exam', name: 'exam', type: 'date', value: course?.exam_date }), h('small', {}, 'With a date, the planner spreads three passes over each lecture.')),
    problem, h('div', { class: 'row' }, h('button', { class: 'btn main' }, course ? 'Save course' : 'Create course'), h('button', { class: 'btn line', type: 'button', onclick: () => box.close() }, 'Cancel'),
      course ? h('button', { class: 'btn danger', type: 'button', onclick: async () => {
        if (!confirm(`Delete the course “${course.name}”? Its lectures stay in your library.`)) return;
        try { await api(`/courses/${course.id}`, { method: 'DELETE' }); box.close(); go('/app/library'); toast('Course deleted'); } catch (error) { problem.textContent = error.message; }
      } }, 'Delete') : null));
  const box = dialog(course ? 'Edit course' : 'New course', form);
}

/* ---------- add ---------- */
async function addPage(_, current) {
  const courses = await api('/courses');
  if (!current()) return;
  let file = null, stop = null, sending = false;
  const wanted = new URLSearchParams(location.search).get('course');
  const picker = h('input', { type: 'file', accept: 'audio/*,video/mp4,video/webm,video/quicktime,.mkv,.m4a,.opus,.flac', hidden: true, onchange: e => { choose(e.target.files[0]); e.target.value = ''; } });
  const zone = h('div', { class: 'zone' }), status = h('p', { role: 'status', class: 'soft' });
  const title = h('input', { id: 'l-title', name: 'title', maxlength: 120, placeholder: 'Week 4: working memory' });
  const course = h('select', { id: 'l-course', name: 'course' }, h('option', { value: '' }, 'No course'), courses.map(c => h('option', { value: c.id, selected: c.id === wanted }, c.name)));
  const submit = h('button', { class: 'btn main' }, 'Add this lecture');
  function choose(next) {
    if (next && next.size > MOST * 1024 * 1024) { toast(`This file is over ${MOST} MB. Export it as MP3 and try again.`); return; }
    file = next || null;
    stop = null;
    submit.disabled = !file;
    if (file && !title.value) title.value = file.name.replace(/\.[^.]+$/, '').replace(/[_\s]+/g, ' ').slice(0, 120);
    zone.replaceChildren(...(file ? [h('p', { class: 'chosen' }, h('strong', {}, file.name), ` ${(file.size / 1048576).toFixed(1)} MB`), h('button', { class: 'btn line small', type: 'button', onclick: () => { title.value = ''; choose(null); } }, 'Choose something else')]
      : [h('h2', {}, 'Drop a recording here'), h('p', {}, `MP3, M4A, WAV, FLAC, OGG, AAC, or video such as MP4. Up to ${HOSTED ? '25 MB and 30 minutes' : '500 MB and 6 hours'}.`),
        h('div', { class: 'row' }, h('button', { class: 'btn main', type: 'button', onclick: () => picker.click() }, icon('upload'), 'Choose a file'), h('button', { class: 'btn line', type: 'button', onclick: async () => { stop = await record(zone, scene, choose); } }, icon('mic'), 'Record now'))]));
  }
  const form = h('form', { class: 'add slab', onsubmit: async e => {
    e.preventDefault();
    if (!file || sending) return;
    sending = submit.disabled = true;
    try {
      const lecture = await upload(file, { title: title.value, course_id: course.value }, p => { if (scene.sound === home) scene.aim({ rise: .3 + p * .5 }); status.textContent = p < 1 ? `Uploading, ${Math.round(p * 100)}%` : 'Saving'; });
      if (current()) go(`/app/lecture/${lecture.id}`); else toast('Lecture added');
    } catch (error) { toast(error.message); status.textContent = ''; submit.disabled = false; } finally { sending = false; }
  } }, zone, picker, h('div', { class: 'two' }, h('div', { class: 'field' }, h('label', { for: 'l-title' }, 'Title'), title), h('div', { class: 'field' }, h('label', { for: 'l-course' }, 'Course'), course)), h('div', { class: 'row' }, submit, status));
  choose(null);
  const over = e => { if (e.dataTransfer?.types.includes('Files')) { e.preventDefault(); zone.classList.toggle('over', e.type === 'dragover'); } };
  const dropped = e => { over(e); if (!stop) choose(e.dataTransfer.files[0]); };
  addEventListener('dragover', over); addEventListener('dragleave', over); addEventListener('drop', dropped);
  frame('Add a lecture', null, [form, h('p', { class: 'tip-line' }, 'Sit near the front, keep the microphone away from fans, and ask the lecturer before you record.')], []);
  return () => { removeEventListener('dragover', over); removeEventListener('dragleave', over); removeEventListener('drop', dropped); stop?.(); };
}

/* ---------- lecture ---------- */
async function lecturePage(id, current) {
  const [lecture, courses] = await Promise.all([api(`/lectures/${id}`), api('/courses')]);
  if (!current()) return;
  document.title = `${lecture.title} | Lecturyzer`;
  root.className = '';
  const remove = async () => {
    if (!confirm(`Delete “${lecture.title}”, its notes and its recording? This can’t be undone.`)) return;
    try { leave?.(); leave = null; await api(`/lectures/${id}`, { method: 'DELETE' }); go('/app/library'); toast('Lecture deleted'); } catch (error) { toast(error.message); route(); }
  };
  if (lecture.status !== 'ready') return processing(lecture, remove, current);
  document.body.classList.add('in-lecture');
  const title = h('h1', { contenteditable: 'plaintext-only', spellcheck: 'false', role: 'textbox', 'aria-label': 'Lecture title', title: 'Click to rename',
    onkeydown: e => { if (e.key === 'Enter') { e.preventDefault(); title.blur(); } if (e.key === 'Escape') { title.textContent = lecture.title; title.blur(); } },
    onblur: async () => {
      const next = title.textContent.trim();
      if (next && next !== lecture.title) try { lecture.title = (await api(`/lectures/${id}`, { method: 'PATCH', body: { title: next } })).title; toast('Renamed'); } catch (error) { toast(error.message); }
      title.textContent = lecture.title;
    } }, lecture.title);
  const course = h('select', { 'aria-label': 'Course', onchange: async () => { try { await api(`/lectures/${id}`, { method: 'PATCH', body: { course_id: course.value || null } }); toast(course.value ? `Moved to ${courseName(courses, course.value)}` : 'Removed from its course'); } catch (error) { toast(error.message); } } },
    h('option', { value: '' }, 'No course'), courses.map(c => h('option', { value: c.id, selected: c.id === lecture.course_id }, c.name)));
  const file = (kind, name) => h('a', { href: `/api/lectures/${id}/export/${kind}`, download: true }, name);
  const menu = h('details', { class: 'menu' }, h('summary', { class: 'btn line small' }, 'Export'), h('div', {}, file('notes.md', 'Notes (Markdown)'), file('transcript.txt', 'Transcript (text)'), file('captions.srt', 'Captions (SRT)'), file('flashcards.csv', 'Flashcards for Anki (CSV)'),
    h('button', { onclick: () => { menu.open = false; root.querySelector('[data-tab=notes]').click(); print(); } }, 'Print notes or save as PDF'), h('button', { class: 'problem', onclick: remove }, 'Delete lecture')));
  const outside = e => { if (!menu.contains(e.target)) menu.open = false; };
  document.addEventListener('click', outside);
  const heading = h('header', { class: 'lecture-head' }, title, h('div', { class: 'row' }, course, menu));
  const close = study(root, lecture, { prefs: me.prefs, heading });
  return () => { document.removeEventListener('click', outside); close(); };
}
function processing(lecture, remove, current) {
  const headline = h('h2', { role: 'status' }), detail = h('p', {}), words = h('p', { class: 'stream', 'aria-label': 'Live transcript' }), bar = h('progress', { max: 1, value: lecture.progress, 'aria-label': 'Progress' }), actions = h('div', { class: 'row' });
  root.replaceChildren(h('section', { class: 'processing' }, h('h1', {}, lecture.title), h('div', { class: 'stream-window' }, words), h('div', { class: 'proc-foot' }, h('div', {}, headline, detail), actions, bar)));
  // The galaxy gathers out of loose stars, and lights up as far as the lecture has been heard.
  let heard = 0, long = lecture.duration, loading = false;
  scene.aim({ rise: .3, rest: .3, tilt: .9, dist: 17, offX: .32, offY: .05 });
  scene.follow = dt => scene.sound === home ? scene.at + dt * .5 : scene.at + (heard * (long || 0) - scene.at) * (1 - Math.exp(-dt * .8));
  async function scenery() {
    if (loading || scene.sound !== home) return;
    loading = true;
    try { const sound = await Sound.load(`/api/lectures/${lecture.id}/spectrogram`); if (!stopped) { scene.sound = sound; scene.at = 0; scene.aim({ rest: .1, glow: 1 }); } } catch { /* not drawn yet: ask again on the next tick */ } finally { loading = false; }
  }
  let after = -1, stopped = false, timer, queue = [], first = null;
  const drip = setInterval(() => {
    for (const w of queue.splice(0, queue.length ? Math.ceil(queue.length / 24) : 0)) words.append(h('span', {}, w + ' '));
    while (words.childElementCount > 26) words.firstChild.remove();
  }, 110);
  async function tick() {
    let s;
    try { s = await api(`/lectures/${lecture.id}/progress?after=${after}`); } catch (error) {
      if (stopped) return;
      if (error.status === 404) { toast(error.message); return go('/app/library'); }
      headline.textContent = 'Reconnecting';
      timer = setTimeout(tick, 2500);
      return;
    }
    if (stopped) return;
    for (const c of s.chunks) { queue.push(...c.words.map(w => w[0])); after = c.i; }
    if (s.status === 'ready') { headline.textContent = 'Ready'; timer = setTimeout(() => current() && route(), 500); return; }
    bar.value = heard = s.progress;
    long = s.duration || long;
    if (s.duration) scenery();
    scene.aim({ hour: .95 * s.progress, rise: .3 + .7 * Math.sqrt(s.progress) });
    headline.textContent = s.status === 'transcribing' ? `Listening, ${Math.round(s.progress * 100)}%` : s.status === 'queued' && s.waiting ? 'Waiting for another lecture to finish' : s.status === 'failed' ? 'This lecture couldn’t be processed' : STATE[s.status];
    if (s.status === 'transcribing') {
      first ??= { at: Date.now(), p: s.progress };
      const gained = s.progress - first.p, spent = (Date.now() - first.at) / 1000, left = gained > .03 && spent > 6 ? spent / gained * (1 - s.progress) : null;
      detail.textContent = left == null ? 'You can leave this page. It carries on in the background.' : `About ${left < 60 ? 'a minute' : duration(left)} left. You can leave this page.`;
    } else detail.textContent = s.status === 'failed' ? s.error : s.status === 'preparing' && s.duration && !HOSTED ? 'Loading the speech model. The first time, it downloads about 650 MB.' : '';
    if (s.status === 'failed') {
      actions.replaceChildren(h('button', { class: 'btn main small', onclick: async () => { try { await api(`/lectures/${lecture.id}/retry`, { method: 'POST' }); route(); } catch (error) { toast(error.message); } } }, 'Try again'), h('button', { class: 'btn danger small', onclick: remove }, 'Delete'));
      return;
    }
    if (!actions.childElementCount) actions.append(h('button', { class: 'btn line small', onclick: remove }, 'Cancel and delete'));
    timer = setTimeout(tick, 900);
  }
  tick();
  return () => { stopped = true; clearTimeout(timer); clearInterval(drip); };
}

/* ---------- review ---------- */
async function reviewPage(_, current) {
  const courseId = new URLSearchParams(location.search).get('course') || '';
  const [due, courses] = await Promise.all([api(`/review${courseId ? `?course=${courseId}` : ''}`), api('/courses')]);
  if (!current()) return;
  const size = me.prefs.session || due.length, deck = due.slice(0, size), box = h('div', { class: 'practice session' }), audio = new Audio();
  const pick = h('select', { 'aria-label': 'Course to review', onchange: () => go(`/app/review${pick.value ? `?course=${pick.value}` : ''}`) }, h('option', { value: '' }, 'All courses, mixed'), courses.map(c => h('option', { value: c.id, selected: c.id === courseId }, c.name)));
  frame('Review', courses.length ? pick : null, box, []);
  if (deck.length) scene.aim({ dim: .4 });
  const run = cardDeck(box, deck, {
    label: c => c.lecture,
    step: (done, knew) => { scene.aim({ dim: .4 + .85 * done, dist: 19 - 5 * done }); if (knew) scene.surge(16); }, // every card you know turns the light back up
    hear: c => h('span', { class: 'row' }, h('button', { class: 'src', onclick: () => { audio.src = `/api/lectures/${c.lecture_id}/audio#t=${c.at}`; audio.currentTime = c.at; audio.play().catch(e => e.name !== 'AbortError' && toast('The recording couldn’t be played.')); clearTimeout(audio.stop); audio.stop = setTimeout(() => audio.pause(), 12000); } }, `Hear it at ${clock(c.at)}`), h('a', { class: 'link', href: `/app/lecture/${c.lecture_id}?t=${c.at}` }, 'Open lecture')),
    grade: (c, knew) => { audio.pause(); return api(`/lectures/${c.lecture_id}/cards/${c.id}`, { method: 'POST', body: { knew } }); },
    finish: (knew, missed) => knew + missed ? [h('h2', {}, `${plural(knew, 'card')} done`), h('p', {}, missed ? `You missed ${missed} along the way and got there. Those return tomorrow.` : 'No misses. Each of these now waits longer before it returns.'),
      due.length > size ? h('button', { class: 'btn main', onclick: route }, `Review ${Math.min(size, due.length - size)} more`) : h('a', { class: 'btn main', href: '/app' }, 'Back to your desk')]
      : [h('h2', {}, 'Nothing to review right now'), h('p', {}, 'Cards return on their own schedule. Leaving a gap is what makes them stick.'), h('a', { class: 'btn main', href: '/app/library' }, 'Go to your library')],
  });
  const keys = e => { if (!e.target.closest('input, select')) run.key(e.key); };
  document.addEventListener('keydown', keys);
  return () => { document.removeEventListener('keydown', keys); clearTimeout(audio.stop); audio.pause(); };
}

/* ---------- search ---------- */
const COMMON = new Set('about does from have help into that their them they this what when where which will with would your'.split(' '));
async function searchPage(_, current) {
  const q = new URLSearchParams(location.search).get('q') || '', results = h('div', { class: 'results' });
  const field = h('input', { type: 'search', name: 'q', value: q, placeholder: 'Why does sleep help memory?', 'aria-label': 'Search every lecture' });
  frame('Search every lecture', null, [h('form', { class: 'big-search', onsubmit: e => { e.preventDefault(); if (field.value.trim()) go(`/app/search?q=${encodeURIComponent(field.value.trim())}`); } }, field, h('button', { class: 'btn main' }, 'Search')), results], []);
  if (!q) { results.replaceChildren(h('p', { class: 'lede' }, 'Search by meaning as well as by word. A question works as well as a phrase, and every result opens at the second it was said.')); field.focus(); return; }
  results.replaceChildren(h('p', { class: 'soft' }, 'Searching'));
  const data = await api(`/search?q=${encodeURIComponent(q)}`);
  if (!current()) return;
  const words = q.toLowerCase().split(/\s+/).filter(w => w.length > 3 && !COMMON.has(w));
  const lit = text => text.split(/(\s+)/).map(p => words.some(w => p.toLowerCase().includes(w)) ? h('mark', {}, p) : p);
  results.replaceChildren(...(data.results.length ? data.results.map(r => h('section', { class: 'slab' }, h('h2', {}, h('a', { href: `/app/lecture/${r.id}` }, r.title)),
    r.moments.map(m => h('a', { class: 'point', href: `/app/lecture/${r.id}?t=${m.start}` }, h('span', { class: 'at' }, clock(m.start)), h('span', {}, lit(m.text))))))
    : [h('p', { class: 'lede' }, data.searched ? `Nothing in ${plural(data.searched, 'lecture')} matches “${q}”. Try fewer words, or the term the lecturer would have used.` : 'There are no finished lectures to search yet.')]));
}

/* ---------- planner ---------- */
async function plannerPage(_, current) {
  const data = await api('/planner');
  if (!current()) return;
  const exams = data.courses.filter(c => c.exam_date && c.exam_date >= data.today).sort((a, b) => a.exam_date.localeCompare(b.exam_date));
  const actions = [exams.length ? h('a', { class: 'btn line', href: '/api/planner.ics', download: true }, 'Add to calendar') : null, h('button', { class: 'btn main', onclick: () => editCourse() }, 'New course')];
  const rest = data.courses.filter(c => !exams.includes(c));
  const others = rest.length ? h('section', { class: 'block' }, h('h2', {}, 'Without an upcoming exam'), h('ul', { class: 'plain' }, rest.map(c => h('li', {}, h('span', {}, c.name), h('button', { class: 'link', onclick: () => editCourse(c) }, 'Set an exam date'))))) : null;
  if (!exams.length) { page('Planner', actions, empty('Work back from the exam', 'Give a course an exam date. The planner spreads three passes over each of its lectures, closer together as the day approaches.', h('button', { class: 'btn main', onclick: () => editCourse() }, 'Create a course')), others); return; }
  const now = new Date(`${data.today}T12:00`), shown = new Date(now), calendar = h('section', { class: 'calendar' });
  const iso = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  function draw() {
    const start = new Date(shown); // five weeks, from the Monday of the week in view
    start.setDate(shown.getDate() - (shown.getDay() + 6) % 7);
    const end = new Date(start);
    end.setDate(start.getDate() + 34);
    const cells = [];
    for (let i = 0; i < 35; i++) {
      const d = new Date(start); d.setDate(start.getDate() + i);
      const key = iso(d), sessions = data.sessions.filter(s => s.date === key), exam = exams.filter(c => c.exam_date === key);
      cells.push(h('div', { class: `${key < data.today ? 'other' : ''} ${key === data.today ? 'today-cell' : ''} ${sessions.length || exam.length ? '' : 'free'}` }, h('time', { datetime: key }, h('span', { class: 'long' }, day(key)), h('span', { class: 'short' }, !i || d.getDate() === 1 ? day(key, { day: 'numeric', month: 'short' }) : d.getDate())),
        exam.map(c => h('strong', { class: 'exam' }, `Exam: ${c.name}`)), sessions.map(s => h('a', { href: `/app/lecture/${s.lecture_id}`, class: s.done ? 'done' : s.missed ? 'missed' : '', title: `${s.pass}, ${s.course}` }, s.done ? `Done: ${s.title}` : s.missed ? `Overdue: ${s.title}` : s.title, h('small', {}, s.pass)))));
    }
    calendar.replaceChildren(h('div', { class: 'block-head' }, h('h2', {}, `${day(iso(start), { day: 'numeric', month: 'long' })} to ${day(iso(end), { day: 'numeric', month: 'long', year: 'numeric' })}`), h('div', { class: 'row' }, h('button', { class: 'btn line small', onclick: () => { shown.setDate(shown.getDate() - 28); draw(); } }, 'Previous'), h('button', { class: 'btn line small', onclick: () => { shown.setDate(shown.getDate() + 28); draw(); } }, 'Next'))),
      h('div', { class: 'weekdays', 'aria-hidden': 'true' }, ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'].map(d => h('span', {}, d))), h('div', { class: 'days' }, cells));
  }
  draw();
  const away = date => Math.round((new Date(`${date}T12:00`) - now) / 864e5);
  page('Planner', actions, h('ul', { class: 'exams' }, exams.map(c => {
    const mine = data.sessions.filter(s => s.course_id === c.id), left = Math.round((new Date(`${c.exam_date}T12:00`) - now) / 864e5);
    const cover = h('canvas', { 'aria-hidden': 'true' }), first = Math.min(0, ...mine.map(s => away(s.date))), span = Math.max(1, left - first);
    sceneCover(cover, c.id);
    return h('li', {}, cover, h('div', { class: 'countdown' }, h('b', {}, left || 'Today'), h('span', {}, left ? `${left === 1 ? 'day' : 'days'} until ${c.name}, ${day(c.exam_date)}` : `is the ${c.name} exam`)),
      h('div', { class: 'exam-plate' }, mine.length ? h('div', { class: 'trail', 'aria-hidden': 'true' }, mine.map(s => h('i', { class: s.done ? 'done' : s.missed ? 'missed' : '', title: `${day(s.date)}: ${s.title}, ${s.pass}`, style: { left: `${(away(s.date) - first) / span * 100}%` } })), h('em', {})) : null, h('p', {}, mine.length ? `${mine.filter(s => s.done).length} of ${mine.length} sessions done` : 'Add lectures to this course to build its plan'), h('button', { class: 'link', onclick: () => editCourse(c) }, 'Change date')));
  })), calendar, h('p', { class: 'soft' }, 'A session counts as done when you review any of that lecture’s flashcards on or after its date.'), others);
}

/* ---------- settings ---------- */
function settingsPage() {
  const section = (title, text, ...content) => h('section', { class: 'setting' }, h('div', {}, h('h2', {}, title), text ? h('p', { class: 'soft' }, text) : null), h('div', {}, content));
  const form = (submitText, fields, act) => {
    const problem = h('p', { class: 'problem', role: 'alert' }), button = h('button', { class: 'btn main' }, submitText);
    const el = h('form', { onsubmit: async e => { e.preventDefault(); problem.textContent = ''; button.disabled = true; try { await act(Object.fromEntries(new FormData(el)), el); } catch (error) { problem.textContent = error.message; } finally { button.disabled = false; } } }, fields, problem, button);
    return el;
  };
  const field = (label, id, props, hint) => h('div', { class: 'field' }, h('label', { for: id }, label), h('input', { id, name: id, required: true, ...props }), hint ? h('small', {}, hint) : null);
  const choice = (label, id, options, value) => h('div', { class: 'field' }, h('label', { for: id }, label), h('select', { id, name: id }, options.map(([v, t]) => h('option', { value: v, selected: v === value }, t))));
  const current = id => field('Current password', id, { type: 'password', autocomplete: 'current-password', name: 'current' });
  page('Settings', null,
    section('Profile', null, form('Save profile', [field('Name', 'name', { value: me.name, maxlength: 80, autocomplete: 'name' }), field('Email', 'email', { type: 'email', value: me.email, autocomplete: 'email' })], async d => { me = await api('/account', { method: 'PATCH', body: d }); document.getElementById('who').textContent = me.name; toast('Profile saved'); })),
    section('Studying', null, form('Save preferences', [choice('Playback speed', 'speed', [.75, 1, 1.25, 1.5, 1.75, 2].map(v => [v, `${v}×`]), me.prefs.speed), choice('Cards in a review session', 'session', [[10, '10'], [20, '20'], [40, '40'], [0, 'Everything that’s ready']], me.prefs.session)], async d => { me = await api('/account', { method: 'PATCH', body: { prefs: { speed: +d.speed, session: +d.session } } }); toast('Preferences saved'); })),
    section('Password', 'Changing it logs out every other browser.', form('Change password', [current('pw-current'), field('New password', 'password', { type: 'password', autocomplete: 'new-password', minlength: 10 }, 'At least 10 characters')], async (d, el) => { await api('/account/password', { method: 'POST', body: d }); el.reset(); toast('Password changed'); })),
    section('Recovery code', 'The only way back in if you forget your password. A new code replaces the old one.', form('Make a new code', [current('rc-current')], async (d, el) => {
      const { recovery } = await api('/account/recovery', { method: 'POST', body: d });
      el.reset();
      dialog('Your new recovery code', h('div', {}, h('p', {}, 'Save this somewhere safe. It won’t be shown again.'), h('p', { class: 'code' }, recovery), h('button', { class: 'btn main', onclick: e => e.target.closest('dialog').close() }, 'I’ve saved it')));
    })),
    section('Your data', 'Notes, transcripts, captions and flashcards for every lecture, in one zip file.', h('a', { class: 'btn line', href: '/api/account/export', download: true }, 'Download everything')),
    section('Delete account', 'Removes your account, recordings and notes for good.', form('Delete my account', [current('del-current')], async d => { if (!confirm('Delete your account and every lecture in it? This can’t be undone.')) return; await api('/account/delete', { method: 'POST', body: d }); location.href = '/'; })));
}

route();
