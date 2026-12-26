// Lecture covers: each one is a view into that lecture's own sound.
import { excerpt, paint, Sound } from './world.js';

const hash = id => [...id].reduce((n, ch) => (n * 31 + ch.charCodeAt(0)) >>> 0, 7);
const HOURS = [.02, .3, .62, .78, .98, .46, .7, .88];
export const coverHour = id => HOURS[hash(id) % HOURS.length];
const pose = id => ({ hour: coverHour(id), spin: hash(id) % 63 / 10, tilt: .62 + hash(id + 'x') % 40 / 100, dist: 20.5 });
const kept = new Map(), jobs = [];
let busy = false;
async function work() {
  if (busy) return;
  busy = true;
  while (jobs.length) {
    const job = jobs.shift();
    try { if (job.canvas.isConnected) await job.run(); } catch (error) { console.warn(error); }
    await new Promise(r => setTimeout(r)); // let the page breathe between paintings
  }
  busy = false;
}
const nearby = new IntersectionObserver(entries => { for (const e of entries) if (e.isIntersecting) { nearby.unobserve(e.target); jobs.push(e.target.job); work(); } }, { rootMargin: '300px' });
function later(canvas, run) {
  canvas.job = { canvas, run };
  nearby.observe(canvas);
}
export async function lectureSound(lecture) {
  if (!kept.has(lecture.id)) kept.set(lecture.id, await excerpt(`/api/lectures/${lecture.id}/spectrogram`, lecture.duration));
  const sound = kept.get(lecture.id);
  if (!sound) { kept.delete(lecture.id); return null; }
  sound.chapters = lecture.chapters?.map(c => ({ start: c.start / lecture.duration * sound.seconds }));
  return sound;
}
export const faded = (due, cards) => 1.1 - .62 * (cards ? due / cards : 0);
// Memory is light: a lecture whose cards are waiting has faded, and reviewing brings it back.
export function lectureCover(canvas, lecture, look = {}) {
  later(canvas, async () => {
    if (!lecture.duration) return;
    const sound = await lectureSound(lecture);
    if (!sound) return;
    paint(canvas, sound, { ...pose(lecture.id), gas: .3, dim: faded(lecture.due, lecture.cards), ...look });
  });
}
export function sceneCover(canvas, id, look) { later(canvas, async () => paint(canvas, await sampleSound(), { ...pose(id), ...look })); } // for something that isn't a recording, such as a course
let sample;
// The sample lecture's chapters start at these seconds.
export const sampleSound = () => sample ??= Sound.load('/static/sample/demo.spec', { loop: true }).then(s => Object.assign(s, { chapters: [0, 53.84, 120, 199.38].map(start => ({ start })) }));
// <canvas data-cover="hour=.3;spin=2;tilt=1">: scenery from the sample lecture. range=from,to lights only that part.
export function sampleCovers(from = document) {
  for (const canvas of from.querySelectorAll('canvas[data-cover]')) {
    const look = Object.fromEntries(canvas.dataset.cover.split(';').map(p => p.split('=')).map(([k, v]) => [k, v.includes(',') ? v.split(',').map(Number) : +v]));
    later(canvas, async () => paint(canvas, await sampleSound(), { hour: .3, ...look }));
  }
}
