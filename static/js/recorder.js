// Records from the microphone and hands back a file. What it hears is chalked up as you speak.
import { h, clock, toast } from './lib.js';
import { CHALK, TINTS, clean, line, slateReady } from './chalk.js';

const BW = 900, BH = 300, ROWS = 3, STEP = 7;
export async function record(root, done) {
  let stream;
  try {
    if (!navigator.mediaDevices || !window.MediaRecorder) throw new Error('unsupported');
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    toast(error.name === 'NotAllowedError' ? 'Microphone access is blocked. Allow it in your browser’s site settings, then try again.'
      : error.name === 'NotFoundError' ? 'No microphone was found. Connect one and try again.' : 'Recording isn’t available in this browser. Choose a file instead.');
    return null;
  }
  if (!root.isConnected) { stream.getTracks().forEach(t => t.stop()); return null; }
  const recorder = new MediaRecorder(stream), parts = [], started = Date.now(), context = new AudioContext(), analyser = context.createAnalyser();
  analyser.fftSize = 2048;
  context.createMediaStreamSource(stream).connect(analyser);
  const samples = new Uint8Array(analyser.fftSize), time = h('strong', {}, '0:00'), canvas = h('canvas', { width: BW * 1.5, height: BH * 1.5, 'aria-hidden': 'true' }), ctx = canvas.getContext('2d');
  ctx.scale(1.5, 1.5);
  slateReady.then(() => clean(ctx, BW, BH));
  let x = 24, row = 0, loud = 0;
  const timer = setInterval(() => {
    analyser.getByteTimeDomainData(samples);
    loud = Math.max(loud * .55, Math.min(1, Math.sqrt(samples.reduce((n, v) => n + ((v - 128) / 128) ** 2, 0) / samples.length) * 5));
    if (x > BW - 24) { x = 24; if (++row === ROWS) { row = 0; clean(ctx, BW, BH); } }
    const y = (row + .5) * BH / ROWS, tall = Math.max(1.5, loud * BH / ROWS * .44);
    line(ctx, [[x, y - tall], [x, y + tall]], loud > .12 ? TINTS[row] : CHALK, 3.6, { wobble: 0 });
    x += STEP;
    time.textContent = clock((Date.now() - started) / 1000);
  }, 70);
  let keep = true;
  const warn = e => e.preventDefault();
  addEventListener('beforeunload', warn);
  recorder.ondataavailable = e => e.data.size && parts.push(e.data);
  recorder.onstop = () => {
    clearInterval(timer);
    stream.getTracks().forEach(t => t.stop());
    context.close();
    removeEventListener('beforeunload', warn);
    if (!keep) return done(null);
    const type = recorder.mimeType.includes('mp4') ? 'mp4' : recorder.mimeType.includes('ogg') ? 'ogg' : 'webm';
    const when = new Date(started).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    done(new File(parts, `Recording ${when.replace(/[:/\\]/g, '.')}.${type}`, { type: recorder.mimeType }));
  };
  const cancel = () => { keep = false; if (recorder.state !== 'inactive') recorder.stop(); };
  recorder.start(1000);
  root.replaceChildren(h('div', { class: 'recording' }, canvas, time, h('p', {}, 'Recording'), h('div', { class: 'row' }, h('button', { class: 'btn main', type: 'button', onclick: () => recorder.stop() }, 'Stop recording'),
    h('button', { class: 'btn line', type: 'button', onclick: () => confirm('Discard this recording?') && cancel() }, 'Discard'))));
  return cancel;
}
