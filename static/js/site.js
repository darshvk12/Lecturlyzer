import { h, api, toast, fillIcons } from './lib.js';
import { chalk } from './chalk.js';
import { sketches } from './drawings.js';
import { enter } from './motion.js';

const $ = (q, from = document) => from.querySelector(q), $$ = (q, from = document) => [...from.querySelectorAll(q)];
const sample = () => fetch('/static/sample/demo.json').then(r => { if (!r.ok) throw new Error('The sample lecture didn’t load. Reload the page to try again.'); return r.json(); });
fillIcons();
$('#site-menu').addEventListener('click', e => e.currentTarget.setAttribute('aria-expanded', $('#site-nav').classList.toggle('open')));
for (const el of $$('[data-chalk]')) chalk(el);
sketches();
enter(document);
if ($('#demo')) Promise.all([sample(), import('./study.js')]).then(([lecture, { study }]) => study($('#demo'), lecture, { demo: true })).catch(error => { $('#demo').textContent = error.message; });
if ($('#hall')) import('./home.js').then(({ home }) => home(sample));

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
