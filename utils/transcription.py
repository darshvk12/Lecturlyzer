"""Audio decoding and speech recognition. Both run on this machine unless a hosted speech service is set up."""
import io
import os
import threading

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import av
import numpy as np

from utils import hosted, remote_speech

RATE = 16000
WINDOW = 120.0        # seconds of audio searched for speech at a time
CHUNK_MIN, CHUNK_MAX = 12.0, 26.0
PEAK_COUNT = 900
# Containers browsers can play and seek as they are. Anything else is re-encoded once.
PLAYABLE = {"mp3", "wav", "m4a", "flac", "ogg"}

_models = None
_lock = threading.Lock()


class AudioError(Exception):
    """A problem with the file itself. The message is safe to show to the user."""


def decode(path):
    """Decode any audio (or the audio track of a video) to 16 kHz mono int16."""
    # One growing buffer, not a list to join: joining would need twice the memory for a moment.
    sound, total, minutes = bytearray(), 0, hosted.limits()["minutes"]
    try:
        with av.open(path) as container:
            if not container.streams.audio:
                raise AudioError("This file has no audio track. Choose a recording with sound.")
            resampler = av.AudioResampler("s16", "mono", RATE)
            frames = container.decode(container.streams.audio[0])
            while True:
                try:
                    frame = next(frames)
                except StopIteration:
                    break
                except av.error.InvalidDataError:
                    continue  # one damaged packet should not lose the lecture
                for out in resampler.resample(frame):
                    sound += out.to_ndarray()[0].tobytes()
                    total = len(sound) // 2
                if total > minutes * 60 * RATE:
                    longest = f"{minutes // 60} hours" if minutes > 60 else f"{minutes} minutes"
                    raise AudioError(f"This recording is longer than {longest}. Split it and add the parts.")
            for out in resampler.resample(None):
                sound += out.to_ndarray()[0].tobytes()
    except (av.error.FFmpegError, OSError) as exc:
        if not sound:
            raise AudioError("This file can't be read as audio. It may be damaged or incomplete.") from exc
    if total < RATE:
        raise AudioError("This recording is shorter than a second. Choose a longer one.")
    return np.frombuffer(sound, np.int16)


def make_playable(samples, path, bit_rate=64000):
    """Write an MP3 the browser can seek in. path can also be an open file."""
    with av.open(path, "w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=RATE, layout="mono")
        stream.bit_rate = bit_rate
        resampler = av.AudioResampler(stream.format or "s16p", "mono", RATE)
        for i in range(0, len(samples), RATE * 10):
            frame = av.AudioFrame.from_ndarray(samples[None, i:i + RATE * 10], format="s16", layout="mono")
            frame.sample_rate = RATE
            for resampled in resampler.resample(frame):
                out.mux(stream.encode(resampled))
        out.mux(stream.encode(None))


def _mp3(samples):
    out = io.BytesIO()
    make_playable(samples, out)
    return out.getvalue()


def peaks(samples):
    """Loudness per slice, 0-100, for drawing the waveform."""
    edges = np.linspace(0, len(samples), PEAK_COUNT + 1).astype(int)
    rms = np.array([
        np.sqrt(np.mean(samples[a:max(b, a + 1)].astype(np.float32) ** 2)) for a, b in zip(edges, edges[1:])
    ])
    top = np.percentile(rms, 98) or 1.0
    return (np.clip(rms / max(top, 1.0), 0, 1) ** 0.7 * 100).round().astype(int).tolist()


SPEC_BANDS = 48


def spectrogram(samples):
    """The picture of the sound: 48 mel bands by time, one byte each, low notes first.

    Returns (columns per second, uint8 array of shape columns x bands).
    """
    seconds = len(samples) / RATE
    rate = 25 if seconds <= 3600 else 12.5 if seconds <= 2 * 3600 else 6.25
    hop, size = int(RATE / rate), 1024
    top, low = 7000.0, 80.0
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(low), mel(top), SPEC_BANDS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(size, 1 / RATE)
    up = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    down = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    bank = np.clip(np.minimum(up, down), 0, None).astype(np.float32)
    bank /= np.maximum(bank.sum(1, keepdims=True), 1e-6)
    window = np.hanning(size).astype(np.float32)
    count = max(1, len(samples) // hop)
    out = np.empty((count, SPEC_BANDS), np.float32)
    for a in range(0, count, 2000):
        starts = np.arange(a, min(a + 2000, count)) * hop
        first, last = starts[0] - size // 2, starts[-1] + size // 2
        part = np.pad(samples[max(first, 0):last], (max(-first, 0), max(last - len(samples), 0)))
        frames = part[(starts - starts[0])[:, None] + np.arange(size)].astype(np.float32) * window
        out[a:a + len(starts)] = np.log10(np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ bank.T + 1)
    out += np.linspace(0, 0.9, SPEC_BANDS, dtype=np.float32)  # speech is quieter up high; lift it so consonants show
    floor, ceiling = np.percentile(out[::7], [35, 99.7])
    return rate, (np.clip((out - floor) / max(ceiling - floor, 0.5), 0, 1) * 255).astype(np.uint8)


def save_spectrogram(samples, path):
    rate, spec = spectrogram(samples)
    with open(path + ".part", "wb") as f:
        f.write(np.array([rate, SPEC_BANDS], "<f4").tobytes() + spec.tobytes())
    os.replace(path + ".part", path)


def load_models():
    global _models
    if remote_speech.enabled():
        return None
    with _lock:
        if _models is None:
            import onnx_asr
            name = os.getenv("ASR_MODEL") or "nemo-parakeet-tdt-0.6b-v3"
            quant = "int8" if name.startswith("nemo-") else None
            cpu = ["CPUExecutionProvider"]
            asr = onnx_asr.load_model(name, quantization=quant, providers=cpu).with_timestamps()
            _models = asr, onnx_asr.load_vad("silero", providers=cpu), "whisper" in name
    return _models


def group_speech(segments):
    """Join short bursts of speech into chunks, cutting at the longest pause available."""
    segments = [list(s) for s in segments]
    groups, start = [], 0
    while start < len(segments):
        end, best, best_gap = start, start, -1.0
        while end < len(segments) and segments[end][1] - segments[start][0] <= CHUNK_MAX:
            length = segments[end][1] - segments[start][0]
            gap = segments[end + 1][0] - segments[end][1] if end + 1 < len(segments) else float("inf")
            if (length >= CHUNK_MIN or gap == float("inf")) and gap > best_gap:
                best, best_gap = end, gap
            elif best_gap < 0:
                best = end
            end += 1
        groups.append(segments[start:best + 1])
        start = best + 1
    return groups


def words_from_tokens(tokens, times, offset):
    words = []
    for token, at in zip(tokens, times):
        if token.startswith((" ", "\u2581")) or not words:
            words.append([token.strip(" \u2581"), round(offset + at, 2)])
        else:
            words[-1][0] += token
    return [w for w in words if w[0]]


def words_from_text(text, group):
    """No word timing from the model: spread words over the time actually spent speaking."""
    words = text.split()
    size = sum(len(w) + 1 for w in words) or 1
    speech = sum(e - s for s, e in group)
    out, done = [], 0
    for word in words:
        at = done / size * speech
        for s, e in group:
            if at <= e - s:
                break
            at -= e - s
        out.append([word, round(min(s + at, e), 2)])
        done += len(word) + 1
    return out


def transcribe(samples, skip=()):
    """Yield (index, fraction done, words) per chunk. words is None for an index in skip."""
    if remote_speech.enabled():
        try:
            yield from remote_speech.transcribe(samples, skip, _mp3, words_from_text)
        except remote_speech.SpeechServiceError as exc:
            raise AudioError(str(exc)) from exc
        return
    asr, vad, is_whisper = load_models()
    options = {"language": os.getenv("ASR_LANGUAGE") or None} if is_whisper else {}
    total, index, window = len(samples), 0, int(WINDOW * RATE)
    for begin in range(0, total, window):
        block = samples[begin:begin + window].astype(np.float32) / 32768
        if len(block) < RATE // 4:
            continue
        found = [(max(s, 0), min(e, len(block) / RATE)) for s, e in vad.segment(block, sample_rate=RATE)]
        # A single unbroken stretch can exceed what the model accepts.
        pieces = []
        for s, e in found:
            while e - s > CHUNK_MAX:
                pieces.append((s, s + CHUNK_MAX - 1))
                s += CHUNK_MAX - 1
            if e - s > 0.1:
                pieces.append((s, e))
        for group in group_speech(pieces):
            start, end = group[0][0], group[-1][1]
            words = None
            if index not in skip:
                clip = np.pad(block[int(start * RATE):int(end * RATE)], (0, RATE // 3))
                result = asr.recognize(clip, sample_rate=RATE, **options)
                offset = begin / RATE
                if result.tokens and result.timestamps:
                    words = words_from_tokens(result.tokens, result.timestamps, offset + start)
                else:
                    words = words_from_text(result.text, [(offset + s, offset + e) for s, e in group])
            yield index, (begin + end * RATE) / total, words
            index += 1
