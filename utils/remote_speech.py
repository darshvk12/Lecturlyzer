"""Speech recognition by a hosted Whisper service (Groq, or anything with the same API).

Used when ASR_API_KEY is set. The audio goes to that service, so nothing heavy runs here.
"""
import io
import os
import re
import time
from difflib import SequenceMatcher

import numpy as np
import requests

RATE = 16000
PART = 300         # seconds sent at a time
SEARCH = 20        # how far back from the end of a part to look for a pause
QUIET = 60         # int16 loudness below which a whole part is treated as silence


class SpeechServiceError(Exception):
    """The message is safe to show."""


def enabled():
    return bool(os.getenv("ASR_API_KEY"))


def parts(samples):
    """Cut into parts of up to PART seconds, each cut placed in the quietest half second near the limit."""
    cuts, start, half = [], 0, RATE // 2
    while len(samples) - start > PART * RATE:
        near = samples[start + (PART - SEARCH) * RATE:start + PART * RATE].astype(np.float32)
        loud = (near[:len(near) // half * half].reshape(-1, half) ** 2).mean(1)
        end = start + (PART - SEARCH) * RATE + int(loud.argmin()) * half + half // 2
        cuts.append((start, end))
        start = end
    return cuts + [(start, len(samples))]


def _plain(word):
    return re.sub(r"[^\w]", "", word).lower()


def timed_words(result, offset, spread):
    """The service's text has punctuation and its word list has times. Put the two together."""
    segments = [s for s in result.get("segments") or []
                if not (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.7)]
    if result.get("segments") and not segments:
        return []  # it heard only silence, and what it wrote is made up
    text = " ".join(s["text"].strip() for s in segments) if segments else result.get("text", "")
    written = text.split()
    heard = [(w["word"].strip(), float(w["start"])) for w in result.get("words") or [] if w.get("word", "").strip()]
    if not written:
        return []
    known = {}
    matcher = SequenceMatcher(None, [_plain(w) for w in written], [_plain(w) for w, _ in heard], autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            known[a + k] = heard[b + k][1]
    if not known:
        spans = [(s["start"], s["end"]) for s in segments] or [(0, float(result.get("duration") or len(written) / 2.5))]
        return [[w, round(at + offset, 2)] for w, at in spread(text, spans)]
    at = np.interp(range(len(written)), sorted(known), [known[i] for i in sorted(known)])
    return [[w, round(float(t) + offset, 2)] for w, t in zip(written, np.maximum.accumulate(at))]


def _ask(audio):
    base = (os.getenv("ASR_API_URL") or "https://api.groq.com/openai/v1").rstrip("/")
    fields = {"model": os.getenv("ASR_API_MODEL") or "whisper-large-v3-turbo", "response_format": "verbose_json",
              "timestamp_granularities[]": ["word", "segment"], "temperature": "0"}
    if os.getenv("ASR_LANGUAGE"):
        fields["language"] = os.environ["ASR_LANGUAGE"]
    for attempt in range(3):
        try:
            response = requests.post(f"{base}/audio/transcriptions", data=fields, timeout=(10, 110),
                                     headers={"Authorization": f"Bearer {os.environ['ASR_API_KEY']}"},
                                     files={"file": ("part.mp3", io.BytesIO(audio), "audio/mpeg")})
        except requests.RequestException as exc:
            print(f"Speech service: {type(exc).__name__}")
            response = None
        if response is not None and response.ok:
            return response.json()
        if response is not None:
            print(f"Speech service answered {response.status_code}")
            if response.status_code in (401, 403):
                raise SpeechServiceError("The speech service refused this site's key. Whoever runs Lecturyzer needs to check it.")
            if response.status_code == 429:
                try:
                    wait = float(response.headers.get("Retry-After") or 5)
                except ValueError:
                    wait = 60
                if wait > 30 or attempt == 2:
                    raise SpeechServiceError("This site has used up its free transcription for now. Try again in an hour or two.")
                time.sleep(wait)
                continue
            if response.status_code < 500:
                raise SpeechServiceError("The speech service couldn't read this recording. Try exporting it as MP3.")
        time.sleep(2 * (attempt + 1))
    raise SpeechServiceError("The speech service can't be reached right now. Your recording is safe, so try again shortly.")


def transcribe(samples, skip, encode, spread):
    """Yield (index, fraction done, words), like the local model does."""
    for index, (start, end) in enumerate(parts(samples)):
        words = None
        if index not in skip:
            piece = samples[start:end]
            loud = float(np.sqrt(np.mean(piece[::4].astype(np.float32) ** 2)))
            words = [] if loud < QUIET / 4 else timed_words(_ask(encode(piece)), start / RATE, spread)
        yield index, end / len(samples), words
