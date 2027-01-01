// How things move: boards are hung, papers are laid down, and the old board slides up its rails.
import { calm } from './lib.js';

const KINDS = [['.framed', 'hang'], ['.exams > li, .forecast, .rail .slate', 'hang'], ['.slab, .sheet-of-paper, .prose', 'lay'], ['h2, h2 ~ p, .row, .chips, .track, .key, .plate, .dial, .empty, .setting, .course-tabs, .tools, .calendar, .ways section, .limits li, .help details', 'rise']];
// Waits until each piece is on the screen, then brings it in. Pieces that arrive together follow one another.
export function enter(root) {
  if (calm()) return;
  const painted = root === document && performance.getEntriesByName('first-contentful-paint').length, scope = root === document ? 'main ' : '', taken = new Set();
  const seen = new IntersectionObserver(list => list.filter(e => e.isIntersecting).forEach((e, i) => {
    seen.unobserve(e.target);
    e.target.style.setProperty('--wait', `${Math.min(i, 9) * 65}ms`);
    e.target.classList.replace('wait', 'now');
  }), { rootMargin: '0px 0px -6% 0px' });
  for (const [query, kind] of KINDS) for (const el of root.querySelectorAll(query.split(', ').map(q => scope + q).join(', '))) {
    // A piece moves once: with its frame or sheet if it is inside one. Headers on the board are written, not moved.
    if (taken.has(el) || el.matches('.chalked, .sr') || el.closest('.vista, .head, .seat, .stage, .entry-page, .processing, .demo, dialog')) continue;
    if ([...taken].some(t => t.contains(el))) continue;
    if (painted && el.getBoundingClientRect().top < innerHeight) continue; // already being read
    taken.add(el);
    el.classList.add('wait', kind);
    seen.observe(el);
  }
}

// Slides a marker (a pill or an underline drawn as a pseudo-element) from one item to another.
export function slide(from, to, pseudo) {
  if (!from || !to || from === to || calm()) return;
  const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
  if (a.width && b.width) to.animate([{ transformOrigin: '0 50%', transform: `translateX(${a.left - b.left}px) scaleX(${a.width / b.width})` }, { transformOrigin: '0 50%', transform: 'none' }], { duration: 380, easing: 'cubic-bezier(.3, 1.3, .5, 1)', pseudoElement: pseudo });
}

// The board that was there goes up its rails and uncovers the next one.
export function raise(root, old) {
  if (!old || calm()) return;
  old.classList.add('raised');
  old.inert = true;
  root.append(old);
  const gone = () => old.remove();
  old.addEventListener('animationend', e => e.target === old && gone());
  setTimeout(gone, 900);
}

// A lecture's board comes off the wall and is carried to the front of the hall.
let carried = null;
export function pick(link) {
  const canvas = link.querySelector('.framed canvas');
  if (!canvas?.width || calm()) return;
  carried = { canvas, box: canvas.parentElement.getBoundingClientRect(), when: performance.now() };
}
export function carry(stage) {
  const c = carried;
  carried = null;
  if (!c || !stage || performance.now() - c.when > 4000) return;
  const copy = document.createElement('canvas'), frame = document.createElement('div'), to = stage.getBoundingClientRect(), { box } = c;
  copy.width = c.canvas.width; copy.height = c.canvas.height;
  copy.getContext('2d').drawImage(c.canvas, 0, 0);
  frame.className = 'framed carried'; frame.setAttribute('aria-hidden', 'true');
  Object.assign(frame.style, { left: `${box.left}px`, top: `${box.top}px`, width: `${box.width}px` });
  frame.append(copy);
  document.body.append(frame);
  const size = Math.min(to.width * .62 / box.width, to.height * .8 / box.height), x = to.left + to.width / 2 - box.left - box.width / 2, y = to.top + to.height * .46 - box.top - box.height / 2;
  const end = `translate(${x}px, ${y}px) scale(${size})`;
  frame.animate([{ transform: 'none', opacity: 1 }, { transform: `translate(${x * .5}px, ${y * .5 - 30}px) scale(${(1 + size) / 2}) rotate(-1.5deg)`, opacity: 1, offset: .5 }, { transform: end, opacity: 1, offset: .78 }, { transform: end, opacity: 0 }], { duration: 950, easing: 'cubic-bezier(.45, 0, .2, 1)' });
  setTimeout(() => frame.remove(), 940);
}
