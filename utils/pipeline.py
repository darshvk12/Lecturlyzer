"""One background worker takes lectures from upload to notes, and picks up where it left off."""
import os
import threading
import traceback

from utils import hosted, llm, question_answer, transcription
from utils.summarizer import make_notes
from utils.text import split_sentences


class Deleted(Exception):
    pass


class Worker:
    def __init__(self, store):
        self.store = store
        self.wake = threading.Event()
        self.current = None

    def start(self):
        self.store.requeue_interrupted()
        threading.Thread(target=self._loop, daemon=True, name="lecture-worker").start()

    def _loop(self):
        while True:
            self.wake.clear()
            try:
                lecture = self.store.next_queued()
            except Exception:
                traceback.print_exc()
                lecture = None
            if lecture:
                self.run(lecture)
            else:
                # Asking a hosted database every few seconds would keep it from ever sleeping.
                self.wake.wait(timeout=600 if self.store.pool else 5)

    def _set(self, lecture_id, **values):
        if not self.store.update(lecture_id, **values):
            raise Deleted

    def run(self, lecture):
        self.current = lecture["id"]
        try:
            self._process(lecture)
        except Deleted:
            self.store.delete(lecture["id"])  # also clears any chunk written after the delete
        except transcription.AudioError as exc:
            self.store.update(lecture["id"], status="failed", error=str(exc))
        except Exception:
            traceback.print_exc()
            self.store.update(lecture["id"], status="failed",
                              error="Something went wrong while processing this lecture. Try again; details are in the server log.")
        finally:
            self.current = None
            if not self.store.get(lecture["id"]):
                remove_file(self.store.audio_path(lecture))

    def _process(self, lecture):
        lecture_id, path = lecture["id"], self.store.audio_path(lecture)
        if lecture["notes"]:  # the transcript was corrected: only the notes need redoing
            return self._analyze(lecture_id)
        self._set(lecture_id, status="preparing", error=None)
        self.store.bring_back(lecture_id, "audio", path)
        samples = transcription.decode(path)
        small = f"{lecture_id}.small.mp3"
        if hosted.on() and lecture["filename"] != small:  # storage is scarce, so keep a small copy
            self._replace_audio(lecture, small, samples, 32000)
        elif path.rsplit(".", 1)[-1] not in transcription.PLAYABLE:
            self._replace_audio(lecture, f"{lecture_id}.mp3", samples, 64000)
        self._set(lecture_id, duration=len(samples) / transcription.RATE, peaks=transcription.peaks(samples))
        spectrogram = self.store.cache_path(lecture_id, "spec")
        transcription.save_spectrogram(samples, spectrogram)
        self.store.keep(lecture_id, "spec", spectrogram)
        try:
            transcription.load_models()
        except Exception as exc:
            traceback.print_exc()
            raise transcription.AudioError(
                "The speech model couldn't be loaded. It downloads once on first use, so check your connection and try again.") from exc

        self._set(lecture_id, status="transcribing")
        done = {idx for idx, _ in self.store.chunks(lecture_id)}
        for index, fraction, words in transcription.transcribe(samples, skip=done):
            if words is not None:
                self.store.add_chunk(lecture_id, index, words)
            self._set(lecture_id, progress=min(fraction, 1))
        del samples
        self._analyze(lecture_id)

    def _replace_audio(self, lecture, filename, samples, bit_rate):
        old, new = self.store.audio_path(lecture), os.path.join(self.store.audio_dir, filename)
        transcription.make_playable(samples, new, bit_rate)
        self.store.keep(lecture["id"], "audio", new)
        self._set(lecture["id"], filename=filename)
        lecture["filename"] = filename
        remove_file(old)

    def _analyze(self, lecture_id):
        sentences = sentences_of(self.store, lecture_id)
        if sum(len(s["words"]) for s in sentences) < 5:
            raise transcription.AudioError("No speech was found in this recording. Check that the lecturer can be heard.")
        self._set(lecture_id, status="analyzing", progress=1)
        notes = make_notes(sentences)
        if llm.enabled():
            notes = llm.rewrite_notes(notes, sentences)
        vectors = self.store.cache_path(lecture_id, "npy")
        question_answer.save_vectors(vectors, lecture_id, sentences)
        self.store.keep(lecture_id, "npy", vectors)
        self._set(lecture_id, status="ready", notes=notes, stale=0)


def sentences_of(store, lecture_id):
    return split_sentences([w for _, words in store.chunks(lecture_id) for w in words])


def correct_sentence(store, lecture_id, index, text):
    """Replace one sentence's words, spreading the new ones over the time it took to say."""
    chunks = store.chunks(lecture_id)
    sentences = split_sentences([w for _, words in chunks for w in words])
    if not 0 <= index < len(sentences):
        return False
    sentence, new = sentences[index], text.split()
    begin = sum(len(s["words"]) for s in sentences[:index])
    size, span = len(sentence["words"]), sentence["end"] - sentence["start"]
    if len(new) == size:
        timed = [[w, at] for w, (_, at) in zip(new, sentence["words"])]
    else:
        letters = sum(len(w) + 1 for w in new)
        timed, done = [], 0
        for w in new:
            timed.append([w, round(sentence["start"] + span * done / letters, 2)])
            done += len(w) + 1
    position, placed = 0, False
    for chunk_index, words in chunks:
        a, b = max(begin - position, 0), min(begin + size - position, len(words))
        position += len(words)
        if a < b:
            store.add_chunk(lecture_id, chunk_index, words[:a] + ([] if placed else timed) + words[b:])
            placed = True
    question_answer.forget(lecture_id)
    remove_file(store.cache_path(lecture_id, "npy"))
    store.forget_file(lecture_id, "npy")
    return True


def remove_file(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"Could not remove {os.path.basename(path)}: {exc.strerror}")
