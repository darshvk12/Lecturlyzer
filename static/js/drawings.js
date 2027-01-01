// The chalk drawings around the site. Each one is drawn by hand, in code, on a 640 by 400 board.
import { CHALK, TINTS, arrow, board, box, line, loop, say, seeded, wipe } from './chalk.js';

const [Y, B, P, G, O] = TINTS;
const wave = (c, x, y, w, tall, color, n = 46, seed = 3) => { const r = seeded(seed); for (let i = 0; i < n; i++) { const v = (.15 + .85 * r() * Math.abs(Math.sin(i * .33 + seed))) * tall; line(c, [[x + i / n * w, y - v / 2], [x + i / n * w, y + v / 2]], typeof color === 'function' ? color(i / n) : color, 4, { wobble: 0 }); } };
const bars = (c, x, y, widths, color = CHALK, gap = 24) => widths.forEach((w, i) => line(c, [[x, y + i * gap], [x + w, y + i * gap - 1]], color, 4, { seed: i }));
const SKETCHES = {
  play(c) {
    say(c, 'Why we forget', 44, 28, 42, Y); line(c, [[44, 88], [290, 85]], Y, 3.5);
    say(c, 'Each time we retrieve a memory we strengthen the path that leads to it, and each', 44, 112, 41, CHALK, { width: 560 });
    line(c, [[226, 318], [268, 286]], '#fff', 15, { wobble: 0 });
  },
  record(c) {
    line(c, [[110, 130], [110, 196], [140, 222], [170, 196], [170, 130], [140, 106], [110, 130]], CHALK, 5, { bend: true });
    line(c, [[84, 186], [100, 238], [140, 256], [180, 238], [196, 186]], CHALK, 5, { bend: true }); line(c, [[140, 258], [140, 306]], CHALK, 5); line(c, [[104, 308], [178, 306]], CHALK, 5);
    wave(c, 250, 200, 340, 190, t => [Y, B, P][Math.floor(t * 3)]);
  },
  hear(c) { wave(c, 50, 110, 540, 120, CHALK, 60); arrow(c, [[320, 190], [318, 246]], Y, 4); say(c, 'hermann ebbinghaus tested', 40, 270, 40, CHALK, { width: 560, align: 'center' }); },
  split(c) {
    bars(c, 44, 62, [180, 200, 160, 190, 120, 200, 170, 185, 90, 180, 150, 120], CHALK, 26);
    [[Y, 50, 62], [B, 158, 166], [P, 272, 270]].forEach(([t, a, mid], i) => { line(c, [[264, a], [284, a + 8], [284, a + 78], [264, a + 88]], t, 4); arrow(c, [[300, mid + 30], [352, mid + 30]], t, 4); say(c, ['Forgetting', 'Memory', 'Recall'][i], 372, mid + 4, 42, t); });
  },
  choose(c) { bars(c, 60, 70, [500, 460, 510, 480, 380, 500, 440, 490, 300], '#a9c0b5', 32); line(c, [[56, 134], [574, 132]], Y, 6); line(c, [[56, 262], [506, 260]], Y, 6); loop(c, 314, 133, 284, 22, P, 4); loop(c, 280, 261, 250, 22, P, 4, 4); },
  cards(c) {
    box(c, 54, 74, 240, 200, CHALK, 4); say(c, 'What does the hippocampus do?', 72, 100, 34, CHALK, { width: 210 });
    arrow(c, [[306, 150], [336, 120], [366, 148]], Y, 4); box(c, 376, 74, 214, 200, G, 4); say(c, 'It helps to store new memories', 394, 100, 34, G, { width: 184 });
    say(c, '1, 3, 7, 16, 35, 90 days', 150, 312, 38, Y);
  },
  ask(c) { say(c, 'Who won the World Cup?', 60, 60, 44, Y); line(c, [[60, 128], [452, 124]], Y, 3); say(c, 'Not in this lecture.', 150, 196, 46, CHALK); arrow(c, [[96, 150], [92, 226], [134, 230]], CHALK, 4); loop(c, 330, 226, 224, 52, P, 4); },
  source(c) { say(c, 'What is interleaving?', 46, 40, 42, Y); wave(c, 50, 250, 540, 120, t => t > .55 && t < .68 ? Y : '#8fb0a2', 60, 5); loop(c, 381, 250, 62, 92, P, 4); arrow(c, [[250, 110], [346, 120], [372, 152]], P, 4); say(c, '2:38', 346, 348, 32, P); },
  notes(c) { say(c, 'Trace and memory', 48, 32, 42, B); line(c, [[48, 92], [348, 89]], B, 4); ['sleep fixes what you learn', 'the hippocampus stores it', 'retrieving makes it stronger'].forEach((t, i) => { loop(c, 60, 146 + i * 76, 8, 8, B, 4); say(c, t, 88, 122 + i * 76, 38, CHALK); }); },
  fix(c) { say(c, 'The forgetting curve is the', 48, 70, 42, CHALK); say(c, 'patent', 48, 156, 46, P); line(c, [[40, 190], [176, 176]], P, 5); arrow(c, [[200, 184], [262, 182]], CHALK, 4); say(c, 'pattern', 284, 156, 46, G); say(c, 'he found.', 450, 158, 42, CHALK); bars(c, 50, 280, [520, 470, 330], '#8fb0a2', 30); },
  search(c) { loop(c, 120, 130, 62, 62, CHALK, 6); line(c, [[164, 176], [216, 232]], CHALK, 9); say(c, 'does sleeping help me remember?', 250, 60, 40, Y, { width: 350 }); arrow(c, [[300, 176], [300, 232]], CHALK, 4); say(c, '"...sleeping after studying improves recall"', 120, 262, 38, CHALK, { width: 480 }); },
  plan(c) {
    line(c, [[40, 250], [590, 248]], CHALK, 5); [[130, Y], [330, B], [500, G]].forEach(([x, t], i) => { line(c, [[x, 236], [x, 262]], CHALK, 4); loop(c, x, 180, 32, 32, t, 5, i); say(c, `${i + 1}`, x - 6, 158, 40, t); });
    line(c, [[590, 160], [590, 290]], P, 7); say(c, 'Exam', 510, 88, 46, P); say(c, '3 passes, closer together each time', 40, 300, 36, CHALK);
  },
  take(c) { box(c, 50, 110, 190, 190, CHALK, 5); say(c, 'Why we forget', 68, 150, 34, Y, { width: 150 }); ['notes', 'captions', 'Anki cards', 'calendar'].forEach((t, i) => { arrow(c, [[254, 206], [330, 60 + i * 92]], [Y, B, P, G][i], 4); say(c, t, 350, 36 + i * 92, 42, [Y, B, P, G][i]); }); },
  students(c) { say(c, 'Exam in', 60, 44, 44, CHALK); say(c, '12 days', 60, 110, 86, Y); line(c, [[60, 226], [330, 220]], P, 5); [0, 1, 2, 3].forEach(i => { box(c, 60 + i * 62, 280, 44, 44, CHALK, 4); if (i < 3) line(c, [[68 + i * 62, 302], [80 + i * 62, 316], [110 + i * 62, 272]], G, 6); }); loop(c, 492, 150, 74, 74, B, 5); line(c, [[492, 150], [492, 96]], B, 5); line(c, [[492, 150], [530, 168]], B, 5); },
  listen(c) { line(c, [[200, 250], [180, 150], [250, 70], [340, 90], [372, 170], [330, 230], [306, 300], [250, 320], [222, 284]], CHALK, 6, { bend: true }); line(c, [[226, 168], [262, 118], [318, 134], [326, 184], [276, 220]], CHALK, 5, { bend: true }); [Y, B, P].forEach((t, i) => line(c, [[420 + i * 48, 110 - i * 14], [444 + i * 52, 180], [420 + i * 48, 250 + i * 14]], t, 6, { bend: true })); },
  share(c) { box(c, 60, 60, 300, 190, CHALK, 5); line(c, [[186, 112], [186, 196], [250, 154], [186, 110]], Y, 6); bars(c, 120, 284, [180], CHALK); say(c, 'Good morning, everyone.', 60, 304, 38, CHALK); [0, 1, 2].forEach(i => { loop(c, 440 + i * 62, 140 + (i % 2) * 30, 22, 24, [B, P, G][i], 5, i); line(c, [[408 + i * 62, 230 + (i % 2) * 30], [440 + i * 62, 184 + (i % 2) * 30], [474 + i * 62, 230 + (i % 2) * 30]], [B, P, G][i], 5, { bend: true }); }); },
  lost(c) { say(c, 'This page', 90, 70, 74, CHALK); say(c, 'was here a minute ago', 90, 180, 56, Y); line(c, [[90, 270], [540, 262]], P, 5); wipe(c, 640, 400, .62); },
};
export function sketches(from = document) {
  for (const canvas of from.querySelectorAll('[data-sketch]')) board(canvas, 640, 400, SKETCHES[canvas.dataset.sketch], { time: 2200, stick: true });
}
