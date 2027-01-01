import io
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as server
from datetime import date, timedelta

from routes import account, lectures
from utils import llm, pipeline, planner, question_answer, summarizer, text, transcription, youtube_recommend
from utils.pipeline import Worker
from utils.store import Store

LECTURE = """Welcome back everyone. Today we look at photosynthesis. Photosynthesis is the process that turns light into chemical energy.
Chlorophyll is the green pigment that absorbs red and blue light. Because chlorophyll reflects green light, leaves look green.
The light reactions happen in the thylakoid membrane. The light reactions split water and release oxygen.
Now let's turn to the Calvin cycle. The Calvin cycle is the set of reactions that builds sugar from carbon dioxide.
The Calvin cycle needs energy from the light reactions. Rubisco is the enzyme that captures carbon dioxide for the Calvin cycle.
Rubisco is slow, so plants make a great deal of rubisco. Next we compare desert plants. Desert plants open their stomata at night to save water.
Stomata are the small pores that let carbon dioxide into the leaf. If stomata stay open, the plant loses water. Thank you and see you next week."""


# Set TEST_DATABASE_URL to run everything against Postgres. Its tables are dropped, so only a local one is accepted.
TEST_DATABASE = os.getenv("TEST_DATABASE_URL")


def empty_database():
    import psycopg
    with psycopg.connect(TEST_DATABASE) as db:
        assert db.info.host in ("localhost", "127.0.0.1")
        db.execute("DROP SCHEMA public CASCADE")
        db.execute("CREATE SCHEMA public")


def words(source=LECTURE, gap=0.4):
    return [[w, round(i * gap, 2)] for i, w in enumerate(source.split())]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in ("LLM_MODEL", "LLM_BASE_URL", "OPENAI_API_KEY", "YOUTUBE_API_KEY", "HOST", "SECRET_KEY", "HTTPS", "DATA_DIR",
                 "HOSTED", "SITE_URL", "DATABASE_URL", "ASR_API_KEY", "ASR_API_URL", "ASR_LANGUAGE"):
        monkeypatch.delenv(name, raising=False)
    if TEST_DATABASE:
        empty_database()
        monkeypatch.setenv("DATABASE_URL", TEST_DATABASE)
    # Word matching instead of the downloaded model keeps these tests fast and offline.
    monkeypatch.setattr(text, "_embedder", None)
    monkeypatch.setattr(text, "_embedder_failed", True)
    question_answer._cache.clear()
    account._failures.clear()


@pytest.fixture
def fake_speech(monkeypatch):
    calls = []

    def transcribe(samples, skip=()):
        half = len(words()) // 2
        for i, part in enumerate((words()[:half], words()[half:])):
            calls.append((i, i in skip))
            yield i, (i + 1) / 2, None if i in skip else part
    monkeypatch.setattr(transcription, "load_models", lambda: None)
    monkeypatch.setattr(transcription, "transcribe", transcribe)
    return calls


@pytest.fixture
def client(tmp_path, fake_speech):
    app = server.create_app(str(tmp_path), start_worker=False)
    client = app.test_client()
    client.store, client.worker = app.extensions["lecturyzer"].values()
    client.recovery = join(client, "a@example.com").get_json()["recovery"]
    return client


def join(client, email, password="correct horse"):
    return client.post("/api/account/signup", json={"name": "Ada", "email": email, "password": password})


@pytest.fixture
def stranger(client):
    other = client.application.test_client()
    assert join(other, "b@example.com").status_code == 201
    return other


def tone(path, seconds=2):
    samples = (np.sin(np.arange(16000 * seconds) / 20) * 9000).astype(np.int16)
    transcription.make_playable(samples, str(path))
    return path


@pytest.fixture
def ready(client, tmp_path):
    with open(tone(tmp_path / "t.mp3"), "rb") as f:
        lecture = client.post("/api/lectures", data={"audio": (f, "bio_101.mp3")}).get_json()
    client.worker.run(client.store.get(lecture["id"]))
    return client.get(f"/api/lectures/{lecture['id']}").get_json()


def test_upload_to_notes(client, ready):
    assert ready["status"] == "ready" and ready["title"] == "bio 101"
    spec = client.get(f"/api/lectures/{ready['id']}/spectrogram").data
    rate, bands = np.frombuffer(spec[:8], "<f4")
    assert bands == transcription.SPEC_BANDS and abs((len(spec) - 8) / bands / rate - ready["duration"]) < 0.2
    names = [t["name"] for t in ready["notes"]["terms"]]
    assert "Calvin cycle" in names and "rubisco" in names
    assert any("photosynthesis" in c["front"] for c in ready["notes"]["cards"])


def test_every_note_quotes_the_moment_it_points_at(ready):
    by_start = {s["start"]: s["text"] for s in ready["sentences"]}
    points = ready["notes"]["overview"] + [p for c in ready["notes"]["chapters"] for p in c["points"]]
    assert points
    for p in points:
        assert p["text"].lower() in by_start[p["start"]].lower()


def test_chapters_cover_everything_once(ready):
    chapters = ready["notes"]["chapters"]
    assert chapters[0]["first"] == 0 and chapters[-1]["last"] == len(ready["sentences"]) - 1
    assert all(b["first"] == a["last"] + 1 for a, b in zip(chapters, chapters[1:]))


def test_quiz_has_one_right_answer(ready):
    assert ready["notes"]["quiz"]
    for q in ready["notes"]["quiz"]:
        assert len(set(q["options"])) == 4 and 0 <= q["answer"] < 4


def test_ask(client, ready):
    url = f"/api/lectures/{ready['id']}/ask"
    good = client.post(url, json={"question": "What is rubisco?"}).get_json()
    assert "enzyme" in good["answer"] and good["sources"][0]["start"] > 0
    assert client.post(url, json={"question": "Who won the football?"}).get_json()["answer"] is None
    assert client.post(url, json={"question": "  "}).status_code == 400
    assert client.post(url, data="nonsense").status_code == 400


def test_flashcard_intervals_grow_and_reset(client, ready):
    url = f"/api/lectures/{ready['id']}/cards/{ready['notes']['cards'][0]['id']}"
    days = [round((client.post(url, json={"knew": True}).get_json()["due"] - time.time()) / 86400) for _ in range(3)]
    assert days == [1, 3, 7]
    assert client.post(url, json={"knew": False}).get_json()["streak"] == 0
    assert client.post(url, json={"knew": "yes"}).status_code == 400
    assert client.post(url[:-3] + "zzz", json={"knew": True}).status_code == 404


def test_exports(client, ready):
    base = f"/api/lectures/{ready['id']}/export/"
    assert client.get(base + "notes.md").text.startswith("# bio 101")
    assert "00:00:00,000 --> " in client.get(base + "captions.srt").text
    assert "Welcome back" in client.get(base + "transcript.txt").text
    assert client.get(base + "flashcards.csv").text.count("\n") >= len(ready["notes"]["cards"])
    assert client.get(base + "passwords").status_code == 404


def test_audio_supports_seeking(client, ready):
    part = client.get(f"/api/lectures/{ready['id']}/audio", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.data) == 100


def test_rename_and_delete(client, ready):
    url = f"/api/lectures/{ready['id']}"
    assert client.patch(url, json={"title": " Biology "}).get_json()["title"] == "Biology"
    assert client.patch(url, json={"title": ""}).status_code == 400
    path = client.store.audio_path(client.store.get(ready["id"]))
    assert client.delete(url).status_code == 204
    assert not os.path.exists(path) and client.get(url).status_code == 404


@pytest.mark.parametrize("name,data", [("notes.pdf", b"x"), ("noextension", b"x"), ("empty.mp3", b"")])
def test_bad_uploads_are_refused(client, name, data):
    reply = client.post("/api/lectures", data={"audio": (io.BytesIO(data), name)})
    assert reply.status_code == 400 and reply.get_json()["error"]
    assert client.get("/api/lectures").get_json() == [] and os.listdir(client.store.audio_dir) == []


def test_damaged_audio_fails_with_a_reason_and_can_be_retried(client):
    lecture = client.post("/api/lectures", data={"audio": (io.BytesIO(b"not audio" * 50), "../../x.mp3")}).get_json()
    client.worker.run(client.store.get(lecture["id"]))
    state = client.get(f"/api/lectures/{lecture['id']}/progress").get_json()
    assert state["status"] == "failed" and "can't be read" in state["error"]
    assert client.post(f"/api/lectures/{lecture['id']}/retry").status_code == 204
    assert client.post(f"/api/lectures/{lecture['id']}/ask", json={"question": "hi"}).status_code == 409


def test_other_websites_cannot_drive_the_server(client):
    assert client.post("/api/sample", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/lectures", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/sample", headers={"Origin": "http://localhost"}).status_code == 201


def test_interrupted_work_resumes_without_redoing_it(client, tmp_path, fake_speech):
    with open(tone(tmp_path / "t.mp3"), "rb") as f:
        lecture_id = client.post("/api/lectures", data={"audio": (f, "a.mp3")}).get_json()["id"]
    client.store.add_chunk(lecture_id, 0, words()[:len(words()) // 2])
    client.store.update(lecture_id, status="transcribing")
    client.store.requeue_interrupted()
    client.worker.run(client.store.next_queued())
    assert fake_speech == [(0, True), (1, False)]
    assert client.store.get(lecture_id)["status"] == "ready"


def test_deleting_mid_transcription_leaves_nothing_behind(client, tmp_path, monkeypatch):
    with open(tone(tmp_path / "t.mp3"), "rb") as f:
        lecture_id = client.post("/api/lectures", data={"audio": (f, "a.mp3")}).get_json()["id"]

    def transcribe(samples, skip=()):
        assert client.delete(f"/api/lectures/{lecture_id}").status_code == 204
        yield 0, 0.5, words()
    monkeypatch.setattr(transcription, "transcribe", transcribe)
    client.worker.run(client.store.get(lecture_id))
    assert client.store.get(lecture_id) is None and client.store.chunks(lecture_id) == []
    assert os.listdir(client.store.audio_dir) == []


def test_speech_grouping_respects_limit_and_loses_nothing():
    rng = np.random.default_rng(1)
    segments, at = [], 0.0
    for _ in range(300):
        size = rng.uniform(0.2, 25)
        segments.append((at, at + size))
        at += size + rng.uniform(0.1, 2)
    groups = transcription.group_speech(segments)
    assert [tuple(s) for g in groups for s in g] == segments
    assert all(g[-1][1] - g[0][0] <= transcription.CHUNK_MAX for g in groups)


def test_words_without_model_timing_stay_inside_speech():
    timed = transcription.words_from_text("one two three four five six", [(0, 2), (10, 12)])
    assert [w for w, _ in timed] == "one two three four five six".split()
    assert all(t <= 2 or 10 <= t <= 12 for _, t in timed)


def polish(worker):
    while worker.later:
        worker._polish()


def test_notes_open_before_the_search_vectors_are_finished(client, ready):
    lecture_id, path = ready["id"], client.store.cache_path(ready["id"], "npy")
    assert client.worker.later and not os.path.exists(path)
    ask = lambda: client.post(f"/api/lectures/{lecture_id}/ask", json={"question": "What is rubisco?"}).get_json()["answer"]
    assert "enzyme" in ask()
    polish(client.worker)
    assert "enzyme" in ask()
    sentences = text.split_sentences(words())
    early, semantic = question_answer._vectors(lecture_id, sentences)
    question_answer.forget(lecture_id)
    fresh, _ = question_answer._vectors(lecture_id, sentences)
    assert np.allclose(early, fresh, atol=1e-5)
    assert os.path.exists(path) == semantic


@pytest.mark.parametrize("steps", [0, 1, 2])
def test_a_correction_or_delete_stops_the_old_search_vectors(client, ready, steps):
    for _ in range(steps):
        if client.worker.later:
            client.worker._polish()
    path = client.store.cache_path(ready["id"], "npy")
    pipeline.correct_sentence(client.store, ready["id"], 0, "Something else entirely.")
    polish(client.worker)
    assert not os.path.exists(path)
    client.worker.run(client.store.get(ready["id"]))
    client.store.delete(ready["id"])
    polish(client.worker)
    assert not os.path.exists(path)


def test_a_new_lecture_goes_before_polishing(client, ready, monkeypatch):
    order, worker = [], client.worker

    class Done(BaseException):
        pass

    def polish_one():
        order.append("polish")
        raise Done
    queue = [{"id": "next"}]
    monkeypatch.setattr(client.store, "next_queued", lambda: queue.pop() if queue else None)
    monkeypatch.setattr(worker, "run", lambda lecture: order.append(lecture["id"]))
    monkeypatch.setattr(worker, "_polish", polish_one)
    worker.wake.set()
    with pytest.raises(Done):
        worker._loop()
    assert order == ["next", "polish"]


def test_very_short_and_long_transcripts():
    tiny = summarizer.make_notes(text.split_sentences(words("Hello there this is short.")))
    assert tiny["overview"] and tiny["chapters"][0]["points"]
    assert len(tiny["chapters"]) == 1 and tiny["quiz"] == []
    start = time.time()
    long = summarizer.make_notes(text.split_sentences(words(" ".join([LECTURE] * 60))))
    assert len(long["chapters"]) > 5 and time.time() - start < 30


def test_language_model_answers_must_cite(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_BASE_URL", "http://x")
    sentences = text.split_sentences(words())
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "It captures carbon [1].")
    reply = question_answer.answer_question("What is rubisco?", "x", sentences)
    assert reply["answer"] == "It captures carbon." and len(reply["sources"]) == 1
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "Trust me.")
    assert question_answer.answer_question("What is rubisco?", "x", sentences)["answer"] is None

    def down(*a, **k):
        raise llm.requests.ConnectionError
    monkeypatch.setattr(llm, "chat", down)
    assert "enzyme" in question_answer.answer_question("What is rubisco?", "x", sentences)["answer"]


def test_language_model_notes_keep_real_sources(monkeypatch):
    sentences = text.split_sentences(words())
    notes = summarizer.make_notes(sentences)
    monkeypatch.setattr(llm, "chat", lambda system, listing, **k: json.dumps(
        {"title": "T", "points": [{"text": "ok", "source": int(listing[1:listing.index("]")])}, {"text": "made up", "source": 9999}]}))
    notes = llm.rewrite_notes(notes, sentences)
    assert all([p["text"] for p in c["points"]] == ["ok"] for c in notes["chapters"])


def test_youtube(monkeypatch, capsys):
    notes = {"terms": [{"name": "rubisco"}, {"name": "Calvin cycle"}]}
    plain = youtube_recommend.recommend(notes)
    assert plain["topics"][0]["videos"] == [] and "rubisco+Calvin+cycle" in plain["topics"][0]["links"][0]["url"]
    monkeypatch.setenv("YOUTUBE_API_KEY", "SECRET")

    def fail(*a, **k):
        raise youtube_recommend.requests.HTTPError("url?key=SECRET")
    monkeypatch.setattr(youtube_recommend.requests, "get", fail)
    assert youtube_recommend.recommend(notes)["note"] and "SECRET" not in capsys.readouterr().out


PAGES = ["/", "/features", "/how-it-works", "/who-its-for", "/demo", "/about", "/help", "/contact", "/privacy", "/terms", "/login", "/signup", "/recover"]


def test_public_pages_link_only_to_pages_that_exist(client):
    visitor = client.application.test_client()
    for page in PAGES:
        reply = visitor.get(page)
        assert reply.status_code == 200, page
        for link in set(__import__("re").findall(r'(?:href|src)="(/[^"#]*)(?:#([^"]*))?"', reply.text)):
            target = visitor.get(link[0])
            assert target.status_code == 200, (page, link)
            assert not link[1] or f'id="{link[1]}"' in target.text, (page, link)
    assert visitor.get("/nope").status_code == 404 and "doesn’t exist" in visitor.get("/nope").text
    assert visitor.get("/app/library").headers["Location"].endswith("/login?next=/app/library")
    assert client.get("/login").headers["Location"].endswith("/app") and client.get("/app/library").status_code == 200


def test_demo_needs_no_account(client):
    visitor = client.application.test_client()
    demo = visitor.get("/api/demo").get_json()
    assert demo["sentences"] and demo["notes"]["chapters"]
    assert "experience" in visitor.post("/api/demo/ask", json={"question": "What is encoding?"}).get_json()["answer"]
    assert visitor.get("/api/demo/resources").get_json()["topics"]


def test_every_private_address_requires_signing_in(client):
    visitor = client.application.test_client()
    checked = 0
    for rule in client.application.url_map.iter_rules():
        if not rule.rule.startswith("/api/") or rule.rule in server.OPEN_API:
            continue
        path = rule.rule.replace("<int:index>", "0")
        path = __import__("re").sub("<[^>]+>", "x", path)
        for method in rule.methods - {"HEAD", "OPTIONS"}:
            assert visitor.open(path, method=method, json={}).status_code == 401, (method, path)
            checked += 1
    assert checked > 25


def test_signup_login_and_logout(client):
    visitor = client.application.test_client()
    assert join(visitor, "A@example.com").status_code == 409
    assert join(visitor, "nope").status_code == 400 and join(visitor, "c@example.com", "short").status_code == 400
    login = lambda pw, email="a@example.com": visitor.post("/api/account/login", json={"email": email, "password": pw})
    assert login("wrong").get_json() == login("wrong", "nobody@example.com").get_json()
    assert login("correct horse", "A@Example.com").status_code == 204
    assert visitor.get("/api/account").get_json()["name"] == "Ada"
    assert "password" not in visitor.get("/api/account").text and "recovery" not in visitor.get("/api/account").text
    visitor.post("/api/account/logout")
    assert visitor.get("/api/account").status_code == 401
    assert "correct horse" not in str(client.store.user_by_email("a@example.com"))


def test_password_guessing_is_slowed_down(client):
    visitor = client.application.test_client()
    codes = [visitor.post("/api/account/login", json={"email": "a@example.com", "password": "x"}).status_code for _ in range(9)]
    assert codes == [401] * 8 + [429]


def test_recovery_code_works_once_and_signs_out_other_browsers(client):
    visitor = client.application.test_client()
    send = lambda code: visitor.post("/api/account/recover", json={"email": "a@example.com", "code": code, "password": "brand new pass"})
    assert send("AAAAA-AAAAA").status_code == 401
    assert send(client.recovery.lower().replace("-", " ")).get_json()["recovery"] != client.recovery
    assert client.get("/api/account").status_code == 401 and visitor.get("/api/account").status_code == 200
    assert send(client.recovery).status_code == 401


def test_change_password_and_preferences(client):
    assert client.post("/api/account/password", json={"current": "no", "password": "another long one"}).status_code == 403
    assert client.post("/api/account/password", json={"current": "correct horse", "password": "another long one"}).status_code == 204
    assert client.get("/api/account").status_code == 200
    assert client.patch("/api/account", json={"prefs": {"speed": 1.5}}).get_json()["prefs"] == {"speed": 1.5, "session": 20}
    assert client.patch("/api/account", json={"prefs": {"speed": 9}}).status_code == 400


def test_people_cannot_reach_each_others_lectures(client, ready, stranger):
    base, course = f"/api/lectures/{ready['id']}", client.post("/api/courses", json={"name": "Biology"}).get_json()["id"]
    for method, path, body in [("GET", "", None), ("PATCH", "", {"title": "x"}), ("DELETE", "", None), ("GET", "/audio", None), ("GET", "/spectrogram", None),
                               ("GET", "/progress", None), ("POST", "/ask", {"question": "hi"}), ("PUT", "/sentences/0", {"text": "x"}), ("POST", "/rebuild", None),
                               ("POST", "/bookmarks", {"at": 1, "text": "x"}), ("GET", "/export/notes.md", None), ("GET", "/resources", None),
                               ("POST", f"/cards/{ready['notes']['cards'][0]['id']}", {"knew": True})]:
        assert stranger.open(base + path, method=method, json=body).status_code == 404, (method, path)
    assert stranger.patch(f"/api/courses/{course}", json={"name": "x"}).status_code == 404
    assert stranger.get("/api/lectures").get_json() == [] and stranger.get("/api/review").get_json() == []
    assert stranger.get("/api/search?q=rubisco").get_json()["results"] == []
    assert client.get(base).get_json()["title"] == "bio 101"


def test_first_account_takes_over_lectures_from_before_accounts(tmp_path):
    app = server.create_app(str(tmp_path / "old"), start_worker=False)
    app.extensions["lecturyzer"]["store"].create("old1", "Old lecture", "old1.mp3")
    first, second = app.test_client(), app.test_client()
    join(first, "a@example.com"), join(second, "b@example.com")
    assert [x["title"] for x in first.get("/api/lectures").get_json()] == ["Old lecture"] and second.get("/api/lectures").get_json() == []


def test_database_from_the_first_version_upgrades(tmp_path):
    import sqlite3
    with sqlite3.connect(tmp_path / "lecturyzer.db") as db:
        db.execute("""CREATE TABLE lectures (id TEXT PRIMARY KEY, title TEXT NOT NULL, filename TEXT NOT NULL, created REAL NOT NULL, status TEXT NOT NULL,
                   progress REAL NOT NULL DEFAULT 0, error TEXT, duration REAL, peaks TEXT, notes TEXT, cards TEXT)""")
        db.execute("INSERT INTO lectures (id, title, filename, created, status) VALUES ('x', 'Kept', 'x.mp3', 1, 'failed')")
    assert Store(str(tmp_path)).get("x")["title"] == "Kept"


def test_correcting_a_sentence_keeps_time_and_updates_notes(client, ready):
    base, before = f"/api/lectures/{ready['id']}", ready["sentences"]
    i = next(s["i"] for s in before if s["text"].startswith("Rubisco is the enzyme"))
    assert client.put(f"{base}/sentences/{i}", json={"text": " "}).status_code == 400
    assert client.put(f"{base}/sentences/9999", json={"text": "x"}).status_code == 404
    after = client.put(f"{base}/sentences/{i}", json={"text": "Zymase is the enzyme that grabs carbon."}).get_json()["sentences"]
    assert after[i]["text"] == "Zymase is the enzyme that grabs carbon." and after[i]["start"] == before[i]["start"]
    assert [s["text"] for s in after[:i] + after[i + 1:]] == [s["text"] for s in before[:i] + before[i + 1:]]
    times = [t for s in after for _, t in s["words"]]
    assert times == sorted(times) and client.get(base).get_json()["stale"]
    client.post(f"{base}/rebuild")
    client.worker.run(client.store.next_queued())
    fresh = client.get(base).get_json()
    assert fresh["status"] == "ready" and not fresh["stale"]
    count = lambda lecture: next(t["count"] for t in lecture["notes"]["terms"] if t["name"] == "rubisco")
    assert count(fresh) == count(ready) - 1


def test_correction_across_a_chunk_boundary(client, ready):
    # The fixture's two chunks meet mid-sentence; find that sentence and replace it.
    cut = len(words()) // 2
    seen = 0
    for s in ready["sentences"]:
        if seen < cut < seen + len(s["words"]):
            break
        seen += len(s["words"])
    after = client.put(f"/api/lectures/{ready['id']}/sentences/{s['i']}", json={"text": "Now this is new."}).get_json()["sentences"]
    assert after[s["i"]]["text"] == "Now this is new." and len(after) == len(ready["sentences"])


def test_search_across_lectures(client, ready):
    found = client.get("/api/search?q=rubisco").get_json()
    assert found["searched"] == 1 and "ubisco" in found["results"][0]["moments"][0]["text"]
    assert client.get("/api/search?q=volcano").get_json()["results"] == [] and client.get("/api/search?q=").status_code == 400


def test_bookmarks(client, ready):
    base = f"/api/lectures/{ready['id']}"
    mark = client.post(f"{base}/bookmarks", json={"at": 1, "text": "<b>check</b> this"}).get_json()
    assert client.get(base).get_json()["bookmarks"][0]["text"] == "<b>check</b> this"
    assert "check" in client.get(f"{base}/export/notes.md").text
    assert client.post(f"{base}/bookmarks", json={"at": 9999, "text": "x"}).status_code == 400
    assert client.delete(f"{base}/bookmarks/{mark['id']}").status_code == 204 and client.delete(f"{base}/bookmarks/{mark['id']}").status_code == 404


def test_courses_review_and_dashboard(client, ready):
    course = client.post("/api/courses", json={"name": "Biology"}).get_json()["id"]
    base, total = f"/api/lectures/{ready['id']}", len(ready["notes"]["cards"])
    assert client.patch(base, json={"course_id": course}).status_code == 200 and client.patch(base, json={"course_id": "zz"}).status_code == 404
    assert len(client.get(f"/api/review?course={course}").get_json()) == total and client.get("/api/review?course=zz").get_json() == []
    client.post(f"{base}/cards/{ready['notes']['cards'][0]['id']}", json={"knew": True})
    data = client.get("/api/dashboard").get_json()
    assert data["week"] == {"answered": 1, "knew": 1}
    assert [d["cards"] for d in data["forecast"][:2]] == [total - 1, 1]
    client.delete(f"/api/courses/{course}")
    assert client.get(base).get_json()["course_id"] is None


def test_planner_through_the_api(client, ready):
    course = client.post("/api/courses", json={"name": "Bio; adv"}).get_json()["id"]
    client.patch(f"/api/lectures/{ready['id']}", json={"course_id": course})
    exam = date.today() + timedelta(days=20)
    for bad in ("soon", (date.today() - timedelta(days=1)).isoformat()):
        assert client.patch(f"/api/courses/{course}", json={"exam_date": bad}).status_code == 400
    client.patch(f"/api/courses/{course}", json={"exam_date": exam.isoformat()})
    sessions = client.get("/api/planner").get_json()["sessions"]
    assert [s["pass"] for s in sessions] == [p for _, p in planner.PASSES]
    assert all(date.today().isoformat() <= s["date"] < exam.isoformat() for s in sessions)
    calendar = client.get("/api/planner.ics").text
    assert calendar.count("BEGIN:VEVENT") == 4 and "Bio\\; adv" in calendar


@pytest.mark.parametrize("days", [0, 1, 2, 5, 40, 200])
def test_plan_fits_before_the_exam(days):
    today = date(2026, 3, 1)
    now = time.mktime(today.timetuple()) + 3600
    course = {"id": "c", "name": "C", "plan_start": today.isoformat(), "exam_date": (today + timedelta(days=days)).isoformat()}
    many = [{"id": str(i), "title": str(i), "course_id": "c", "status": "ready", "created": now} for i in range(12)]
    plan = planner.build_plan([course], many, [], today)
    assert {s["lecture_id"] for s in plan} == {str(i) for i in range(12)}
    assert all(today.isoformat() <= s["date"] <= max(course["exam_date"], today.isoformat()) for s in plan)
    done = planner.build_plan([course], many, [{"lecture_id": "3", "at": time.mktime(date.fromisoformat(next(s for s in plan if s["lecture_id"] == "3")["date"]).timetuple()) + 60}], today)
    assert [s["done"] for s in done if s["lecture_id"] == "3"][0] and not any(s["done"] for s in done if s["lecture_id"] != "3")


def test_export_everything_then_delete_the_account(client, ready):
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(client.get("/api/account/export").data)).namelist()
    assert "bio 101/notes.md" in names and "bio 101/captions.srt" in names
    assert client.post("/api/account/delete", json={"current": "wrong"}).status_code == 403
    assert client.post("/api/account/delete", json={"current": "correct horse"}).status_code == 204
    assert client.get("/api/account").status_code == 401
    assert os.listdir(client.store.audio_dir) == [] and os.listdir(client.store.cache_dir) == [] and client.store.user_by_email("a@example.com") is None
