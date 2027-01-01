// Small helpers. Text always goes in as text nodes, never as HTML.
import { ICONS } from './icons.js';

export const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key === 'style') for (const [k, v] of Object.entries(value)) el.style.setProperty(k, v);
    else el.setAttribute(key, value === true ? '' : value);
  }
  el.append(...children.flat(4).filter(c => c != null && c !== false));
  return el;
}

const NS = 'http://www.w3.org/2000/svg';
const PATHS = {
  play: 'M8 5.2v13.6c0 .8.9 1.3 1.6.8l10-6.8c.6-.4.6-1.2 0-1.6l-10-6.8c-.7-.5-1.6 0-1.6.8z', pause: 'M7 4h3.500v16H7zM13.500 4H17v16h-3.500z',
};
export function icon(name) {
  const svg = document.createElementNS(NS, 'svg'), solid = PATHS[name];
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', solid ? 'ico solid' : 'ico');
  for (const [tag, props] of solid ? [['path', { d: solid }]] : ICONS[name]) {
    const part = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(props)) part.setAttribute(k, v);
    svg.append(part);
  }
  return svg;
}
export const fillIcons = (from = document) => { for (const el of from.querySelectorAll('[data-icon]')) { el.prepend(icon(el.dataset.icon)); el.removeAttribute('data-icon'); } };

export function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0)), mm = Math.floor(s / 60) % 60, ss = String(s % 60).padStart(2, '0');
  return s >= 3600 ? `${Math.floor(s / 3600)}:${String(mm).padStart(2, '0')}:${ss}` : `${mm}:${ss}`;
}
export function duration(seconds) {
  if (seconds == null) return '';
  const m = Math.round(seconds / 60);
  if (m < 1) return `${Math.round(seconds)} sec`;
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} hr ${m % 60} min`;
}
export const plural = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;
export const day = (iso, options = { weekday: 'short', day: 'numeric', month: 'short' }) => new Date(`${iso}T12:00`).toLocaleDateString(undefined, options);
export const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;

export const HOSTED = 'hosted' in document.body.dataset; // a small free copy, whose server sleeps when unused
if (HOSTED) fetch('/api/awake').catch(() => {});

export async function api(path, { method = 'GET', body } = {}) {
  let response;
  const slow = HOSTED && setTimeout(() => toast('Waking the server. This takes about a minute when nobody has used it for a while.', 60000), 5000);
  try {
    response = await fetch(`/api${path}`, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body && JSON.stringify(body) });
  } catch { throw new Error('Lecturyzer can’t be reached. Check your connection and try again.'); }
  finally { if (slow) { clearTimeout(slow); if (waking) hush(); } }
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (response.status === 401 && location.pathname.startsWith('/app')) location.href = `/login?next=${encodeURIComponent(location.pathname)}`;
  if (!response.ok) throw Object.assign(new Error(data?.error || 'The server returned an error.'), { status: response.status });
  return data;
}

export function upload(file, fields, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData(), xhr = new XMLHttpRequest();
    form.append('audio', file);
    for (const [k, v] of Object.entries(fields)) if (v) form.append(k, v);
    xhr.open('POST', '/api/lectures');
    xhr.responseType = 'json';
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => xhr.status === 201 ? resolve(xhr.response) : reject(new Error(xhr.response?.error || (xhr.status === 413 ? 'This file is too big for this copy of Lecturyzer. Export it as MP3 and try again.' : 'The upload failed. Try again.')));
    xhr.onerror = () => reject(new Error('The upload was interrupted. Check your connection and try again.'));
    xhr.send(form);
  });
}

let timer, waking = false;
const hush = () => { waking = false; document.getElementById('toast').classList.remove('show'); };
export function toast(message, time = 5000) {
  waking = time > 5000;
  const el = document.getElementById('toast');
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(timer);
  timer = setTimeout(() => el.classList.remove('show'), time);
}

// Copies what an element says. Some browsers refuse the clipboard, so the text is also selected and copied the older way.
export async function copyText(el) {
  try { await navigator.clipboard.writeText(el.textContent); return true; } catch { /* refused: try the older way */ }
  getSelection().selectAllChildren(el);
  try { return document.execCommand('copy'); } catch { return false; }
}
