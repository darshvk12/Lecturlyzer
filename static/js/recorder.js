// Records from the microphone and hands back a file. What it hears becomes stars as you speak.
import { h, clock, toast } from './lib.js';
import { LiveSound } from './world.js';

const BANDS = 48, mel = f => 2595 * Math.log10(1 + f / 700), hz = m => 700 * (10 ** (m / 2595) - 1);

export async function record(root, scene, done) {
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
  analyser.smoothingTimeConstant = .5;
  context.createMediaStreamSource(stream).connect(analyser);
  const bins = new Uint8Array(analyser.frequencyBinCount), width = context.sampleRate / analyser.fftSize, live = new LiveSound(), time = h('strong', {}, '0:00');
  const edge = i => hz(mel(80) + (mel(7000) - mel(80)) * i / BANDS) / width;
  const elapsed = () => (Date.now() - started) / 1000;
  const timer = setInterval(() => {
    analyser.getByteFrequencyData(bins);
    live.add(elapsed(), Float32Array.from({ length: BANDS }, (_, b) => {
      const from = Math.floor(edge(b)), to = Math.max(from + 1, Math.ceil(edge(b + 1)));
      let sum = 0;
      for (let i = from; i < to; i++) sum += bins[i];
      return (sum / (to - from) / 255) ** 1.4 * .95;
    }));
    time.textContent = clock(elapsed());
  }, 40);
  const before = scene.sound;
  scene.sound = live;
  scene.follow = () => -elapsed();
  scene.aim({ rise: 1, glow: 1, dive: 1 });
  let keep = true;
  const warn = e => e.preventDefault();
  addEventListener('beforeunload', warn);
  recorder.ondataavailable = e => e.data.size && parts.push(e.data);
  recorder.onstop = () => {
    clearInterval(timer);
    stream.getTracks().forEach(t => t.stop());
    context.close();
    removeEventListener('beforeunload', warn);
    if (scene.sound === live) { const end = scene.at; scene.follow = keep ? () => end : null; scene.aim({ glow: 0 }); if (!keep) { scene.sound = before; scene.at = 20; scene.aim({ rise: .3, dive: 0 }); } }
    if (!keep) return done(null);
    const type = recorder.mimeType.includes('mp4') ? 'mp4' : recorder.mimeType.includes('ogg') ? 'ogg' : 'webm';
    const when = new Date(started).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    done(new File(parts, `Recording ${when.replace(/[:/\\]/g, '.')}.${type}`, { type: recorder.mimeType }));
  };
  const cancel = () => { keep = false; if (recorder.state !== 'inactive') recorder.stop(); };
  recorder.start(1000);
  root.replaceChildren(h('div', { class: 'recording' }, time, h('p', {}, 'Every sound you make becomes a star'), h('div', { class: 'row' }, h('button', { class: 'btn main', type: 'button', onclick: () => recorder.stop() }, 'Stop recording'),
    h('button', { class: 'btn line', type: 'button', onclick: () => confirm('Discard this recording?') && cancel() }, 'Discard'))));
  return cancel;
}
