"""The small public copy: hosted speech, a disk that gets wiped, and limits."""
import glob
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from test_app import TEST_DATABASE, client, fake_speech, isolated, join, ready, tone, words  # noqa: F401
from utils import remote_speech, transcription

SITE = "https://lecturyzer.example"


@pytest.fixture
def hosted_copy(monkeypatch, isolated):
    monkeypatch.setenv("HOSTED", "1")
    monkeypatch.setenv("SITE_URL", SITE)


@pytest.fixture
def service(monkeypatch, isolated):
    """A stand-in for the speech service. Put (status, headers, body) replies in .replies."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            server.requests.append((self.path, self.headers["Authorization"], self.rfile.read(int(self.headers["Content-Length"]))))
            status, headers, body = server.replies.pop(0) if len(server.replies) > 1 else server.replies[0]
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies = [], [(200, {}, heard("Hello there. This is a lecture."))]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ASR_API_KEY", "test-key")
    monkeypatch.setenv("ASR_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(remote_speech.time, "sleep", lambda s: None)
    yield server
    server.shutdown()
    server.server_close()


def heard(text, silence=False):
    bare = [w.strip(".,").lower() for w in text.split()]
    return {"text": text, "duration": len(bare) * .5, "words": [{"word": w, "start": i * .5, "end": i * .5 + .4} for i, w in enumerate(bare)],
            "segments": [{"text": f" {text}", "start": 0, "end": len(bare) * .5, "no_speech_prob": .95 if silence else .01,
                          "avg_logprob": -1.2 if silence else -.2}]}


def noise(seconds):
    return (np.random.default_rng(1).normal(0, 3000, 16000 * seconds)).astype(np.int16)


def test_hosted_speech_joins_punctuation_with_times(service):
    [(index, fraction, got)] = transcription.transcribe(noise(5))
    assert (index, fraction) == (0, 1)
    assert got[:3] == [["Hello", 0.0], ["there.", .5], ["This", 1.0]]
    path, key, sent = service.requests[0]
    assert path == "/v1/audio/transcriptions" and key == "Bearer test-key"
    assert b"whisper-large-v3-turbo" in sent and b"verbose_json" in sent and sent.count(b"timestamp_granularities[]") == 2


def test_long_recordings_are_cut_at_pauses_and_resume(service):
    samples = noise(640)
    samples[16000 * 290:16000 * 291] = 0
    cuts = remote_speech.parts(samples)
    assert cuts[0][0] == 0 and cuts[-1][1] == len(samples) and all(a[1] == b[0] for a, b in zip(cuts, cuts[1:]))
    assert 290 <= cuts[0][1] / 16000 <= 291 and all(b - a <= 300 * 16000 for a, b in cuts)
    out = list(transcription.transcribe(samples, skip={0}))
    assert out[0][2] is None and len(service.requests) == len(cuts) - 1
    assert out[1][2][0][1] == round(cuts[1][0] / 16000, 2)


def test_words_the_service_timed_differently_still_get_times():
    result = heard("It costs twenty five dollars today.")
    result["words"][2:4] = [{"word": "25", "start": 1.0, "end": 1.9}]
    times = [t for _, t in remote_speech.timed_words(result, 100, transcription.words_from_text)]
    assert len(times) == 6 and times == sorted(times) and times[0] == 100 and times[-1] == 102.5
    result.pop("words")
    assert len(remote_speech.timed_words(result, 0, transcription.words_from_text)) == 6


def test_silence_is_not_turned_into_words(service):
    assert list(transcription.transcribe(np.zeros(16000 * 3, np.int16)))[0][2] == [] and not service.requests
    service.replies = [(200, {}, heard("Thank you.", silence=True))]
    assert list(transcription.transcribe(noise(3)))[0][2] == []


@pytest.mark.parametrize("reply, message", [((401, {}, {}), "key"), ((429, {"Retry-After": "900"}, {}), "used up"),
                                            ((400, {}, {}), "couldn't read"), ((500, {}, {}), "can't be reached")])
def test_speech_service_problems_are_explained(service, reply, message):
    service.replies = [reply]
    with pytest.raises(transcription.AudioError, match=message):
        list(transcription.transcribe(noise(3)))
    assert len(service.requests) == (3 if reply[0] == 500 else 1)


def test_a_short_wait_or_hiccup_is_retried(service):
    service.replies = [(429, {"Retry-After": "2"}, {}), (503, {}, {}), (200, {}, heard("Made it."))]
    assert list(transcription.transcribe(noise(3)))[0][2][0][0] == "Made"


def test_only_the_website_may_act_across_origins(hosted_copy, client):
    ok = client.post("/api/courses", json={"name": "Biology"}, headers={"Origin": SITE})
    assert ok.status_code == 201
    for origin in ("https://evil.example", "http://lecturyzer.example", SITE + ".evil.example"):
        assert client.post("/api/courses", json={"name": "x"}, headers={"Origin": origin}).status_code == 403


def test_hosted_limits(hosted_copy, client, monkeypatch):
    for _ in range(5):
        assert client.post("/api/sample").status_code == 201
    full = client.post("/api/sample")
    assert full.status_code == 409 and "up to 5" in full.get_json()["error"]
    assert client.application.config["MAX_CONTENT_LENGTH"] == 25 * 1024 * 1024
    monkeypatch.setattr(client.store, "count_users", lambda since: 25)
    assert join(client.application.test_client(), "late@example.com").status_code == 503
    monkeypatch.setattr(client.store, "count_lectures", lambda user_id=None: 0 if user_id else 60)
    assert client.post("/api/sample").status_code == 503


def test_sample_needs_no_transcription_when_hosted(hosted_copy, client, fake_speech):
    lecture = client.post("/api/sample").get_json()
    client.worker.run(client.store.get(lecture["id"]))
    done = client.get(f"/api/lectures/{lecture['id']}").get_json()
    assert done["status"] == "ready" and done["sentences"][0]["text"] == "Welcome back."
    assert client.store.get(lecture["id"])["filename"].endswith(".small.mp3")
    assert client.get(f"/api/lectures/{lecture['id']}/audio").status_code == 200


def test_awake_needs_no_account(client):
    assert client.application.test_client().get("/api/awake").get_json() == {"awake": True}


@pytest.mark.skipif(not TEST_DATABASE, reason="needs TEST_DATABASE_URL")
def test_everything_survives_a_wiped_disk(hosted_copy, client, ready):
    base = f"/api/lectures/{ready['id']}"
    before = {kind: client.get(f"{base}/{kind}").data for kind in ("audio", "spectrogram")}
    for path in glob.glob(os.path.join(client.store.audio_dir, "*")) + glob.glob(os.path.join(client.store.cache_dir, "*")):
        os.remove(path)
    assert {kind: client.get(f"{base}/{kind}").data for kind in before} == before
    assert client.get(base).get_json()["sentences"] == ready["sentences"]
    assert client.delete(base).status_code == 204
    with client.store._db() as db:
        assert db.execute("SELECT COUNT(*) AS n FROM files").fetchone()["n"] == 0


def test_static_site_matches_the_app(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "build_site.py", str(tmp_path)], cwd=root, check=True, capture_output=True)
    for name in ("index", "features", "privacy", "login", "app", "404"):
        with open(tmp_path / f"{name}.html", encoding="utf-8") as f:
            assert "data-hosted" in f.read(), name
    with open(tmp_path / "privacy.html", encoding="utf-8") as f:
        page = f.read()
    assert "Groq" in page and "Neon" in page and "on the machine it runs on" not in page
    with open(os.path.join(root, "vercel.json"), encoding="utf-8") as f:
        policy = json.load(f)["headers"][0]["headers"][-1]["value"]
    with open(os.path.join(root, "app.py"), encoding="utf-8") as f:
        source = f.read().replace('"\n            "', "")
    assert policy in source
