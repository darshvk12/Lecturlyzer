"""Everything a signed-in person does with lectures, courses, cards and plans."""
import json
import os
import re
import shutil
import time
from datetime import date, datetime, timedelta
from functools import lru_cache

from flask import Blueprint, Response, abort, current_app, g, jsonify, request, send_file

from routes.common import body, find_course, find_lecture, store, text, worker
from utils import hosted, transcription
from utils.exports import MAKERS
from utils.pipeline import correct_sentence, remove_file, sentences_of
from utils.planner import build_plan, to_ics
from utils.question_answer import answer_question, search_lectures
from utils.youtube_recommend import recommend

bp = Blueprint("lectures", __name__, url_prefix="/api")
EXTENSIONS = {"mp3", "wav", "m4a", "flac", "ogg", "oga", "opus", "aac", "wma", "webm", "mp4", "mov", "mkv"}
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "sample")
DAY = 86400
INTERVALS = (1, 3, 7, 16, 35, 90)  # days until a card returns after each correct answer in a row


def due_cards(lecture):
    now, states = time.time(), lecture["cards"] or {}
    return [c for c in (lecture["notes"] or {}).get("cards", []) if states.get(c["id"], {}).get("due", 0) <= now]


def summary(lecture):
    notes = lecture["notes"] or {}
    return {
        **{k: lecture[k] for k in ("id", "title", "created", "status", "progress", "error", "duration", "course_id", "position", "opened")},
        "due": len(due_cards(lecture)), "cards": len(notes.get("cards", [])),
        "terms": [t["name"] for t in notes.get("terms", [])[:4]],
        "chapters": [{k: c[k] for k in ("title", "start", "end")} for c in notes.get("chapters", [])],
    }


def with_chapter_bounds(notes, sentences):
    """Chapters are stored by time. Work out which sentences they hold now, since corrections can change the count."""
    starts = [c["start"] for c in notes["chapters"]]
    for i, c in enumerate(notes["chapters"]):
        until = starts[i + 1] if i + 1 < len(starts) else float("inf")
        inside = [s["i"] for s in sentences if (s["start"] >= c["start"] - 0.01 or i == 0) and s["start"] < until - 0.01]
        c["first"], c["last"] = (inside[0], inside[-1]) if inside else (0, -1)
    return notes


# --- the public demo ----------------------------------------------------

@lru_cache(1)
def demo_lecture():
    with open(os.path.join(SAMPLE_DIR, "demo.json"), encoding="utf-8") as f:
        return json.load(f)


@bp.get("/demo")
def demo():
    return jsonify(demo_lecture())


@bp.post("/demo/ask")
def demo_ask():
    question = text(body(), "question", 300, "Type a question first.")
    return jsonify(answer_question(question, "demo", demo_lecture()["sentences"], use_llm=False,
                                   path=os.path.join(SAMPLE_DIR, "demo.npy")))


@bp.get("/demo/resources")
def demo_resources():
    return jsonify(recommend(demo_lecture()["notes"], videos=False))


# --- library --------------------------------------------------------------

@bp.get("/lectures")
def list_lectures():
    return jsonify([summary(x) for x in store().list(g.user["id"])])


def add(title, extension, save, course_id=None, words=None):
    if course_id:
        find_course(course_id)
    limits = hosted.limits()
    if limits["per_person"] and store().count_lectures(g.user["id"]) >= limits["per_person"]:
        abort(409, f"This free copy keeps up to {limits['per_person']} lectures each. Delete one to add another.")
    if limits["in_total"] and store().count_lectures() >= limits["in_total"]:
        abort(503, "This free copy of Lecturyzer is full right now. The live demo still works.")
    lecture_id = store().new_id()
    filename = f"{lecture_id}.{extension}"
    path = os.path.join(store().audio_dir, filename)
    try:
        save(path)
        if os.path.getsize(path) == 0:
            abort(400, "This file is empty. Choose another recording.")
        store().keep(lecture_id, "audio", path)
    except BaseException:
        remove_file(path)
        store().forget_file(lecture_id, "audio")
        raise
    if words:
        store().add_chunk(lecture_id, 0, words)
    store().create(lecture_id, title, filename, g.user["id"], course_id or None)
    worker().wake.set()
    return jsonify(summary(store().get(lecture_id))), 201


@bp.post("/lectures")
def upload():
    file = request.files.get("audio")
    if not file or not file.filename:
        abort(400, "Choose a recording to add.")
    name, dot, extension = os.path.basename(file.filename.replace("\\", "/")).rpartition(".")
    extension = extension.lower()
    if not dot or extension not in EXTENSIONS:
        abort(400, "That file type isn't supported. Use MP3, M4A, WAV, FLAC, OGG, AAC, or a video such as MP4.")
    title = request.form.get("title", "").strip() or re.sub(r"[_\s]+", " ", name).strip() or "Untitled lecture"
    return add(title[:120], extension, file.save, request.form.get("course_id"))


@bp.post("/sample")
def sample():
    return add("Why we forget (sample)", "mp3", lambda path: shutil.copyfile(os.path.join(SAMPLE_DIR, "why-we-forget.mp3"), path),
               # The words are already known, so a free copy doesn't spend its transcription allowance on them.
               words=[w for s in demo_lecture()["sentences"] for w in s["words"]] if hosted.on() else None)


@bp.get("/lectures/<lecture_id>")
def get_lecture(lecture_id):
    lecture = find_lecture(lecture_id)
    data = summary(lecture) | {"states": lecture["cards"] or {}, "stale": bool(lecture["stale"])}
    if lecture["notes"] and lecture["status"] == "ready":
        store().update(lecture_id, opened=time.time())
        data["sentences"] = sentences_of(store(), lecture_id)
        data["notes"] = with_chapter_bounds(lecture["notes"], data["sentences"])
        data["bookmarks"] = store().bookmarks(lecture_id)
    return jsonify(data)


@bp.get("/lectures/<lecture_id>/progress")
def progress(lecture_id):
    lecture = find_lecture(lecture_id)
    chunks = store().chunks(lecture_id, request.args.get("after", -1, type=int))
    return jsonify(**{k: lecture[k] for k in ("status", "progress", "error", "duration")},
                   waiting=lecture["status"] == "queued" and worker().current not in (None, lecture_id),
                   chunks=[{"i": i, "words": words} for i, words in chunks])


@bp.patch("/lectures/<lecture_id>")
def update(lecture_id):
    find_lecture(lecture_id)
    data, changes = body(), {}
    if "title" in data:
        changes["title"] = text(data, "title", 120, "A lecture needs a title.")
    if "course_id" in data:
        changes["course_id"] = find_course(data["course_id"])["id"] if data["course_id"] else None
    if "position" in data:
        if isinstance(data["position"], bool) or not isinstance(data["position"], (int, float)) or not 0 <= data["position"] < 1e6:
            abort(400, "position must be a number of seconds.")
        changes["position"] = data["position"]
    if not changes:
        abort(400, "There is nothing to change.")
    store().update(lecture_id, **changes)
    return jsonify(changes)


@bp.delete("/lectures/<lecture_id>")
def delete(lecture_id):
    lecture = find_lecture(lecture_id)
    store().delete(lecture_id)
    if worker().current != lecture_id:  # otherwise the worker notices and removes the file itself
        remove_file(store().audio_path(lecture))
    return "", 204


@bp.post("/lectures/<lecture_id>/retry")
def retry(lecture_id):
    if find_lecture(lecture_id)["status"] != "failed":
        abort(409, "Only a lecture that failed can be tried again.")
    store().update(lecture_id, status="queued", error=None)
    worker().wake.set()
    return "", 204


@bp.get("/lectures/<lecture_id>/audio")
def audio(lecture_id):
    path = store().audio_path(find_lecture(lecture_id))
    if not store().bring_back(lecture_id, "audio", path):
        abort(404)
    return send_file(path, conditional=True)


@bp.get("/lectures/<lecture_id>/spectrogram")
def spectrogram(lecture_id):
    lecture = find_lecture(lecture_id)
    path = store().cache_path(lecture_id, "spec")
    if not store().bring_back(lecture_id, "spec", path):
        if lecture["status"] != "ready":
            abort(404, "The picture of the sound isn't ready yet.")
        store().bring_back(lecture_id, "audio", store().audio_path(lecture))
        transcription.save_spectrogram(transcription.decode(store().audio_path(lecture)), path)
    return send_file(path, mimetype="application/octet-stream", conditional=True, max_age=3600)


@bp.put("/lectures/<lecture_id>/sentences/<int:index>")
def correct(lecture_id, index):
    lecture = find_lecture(lecture_id, ready=True)
    if lecture["status"] != "ready":
        abort(409, "The notes are being updated. Try again in a moment.")
    if not correct_sentence(store(), lecture_id, index, text(body(), "text", 2000, "A sentence can't be empty.")):
        abort(404, "That sentence is no longer there. Reload the page.")
    store().update(lecture_id, stale=1)
    sentences = sentences_of(store(), lecture_id)
    return jsonify(sentences=sentences, notes=with_chapter_bounds(lecture["notes"], sentences))


@bp.post("/lectures/<lecture_id>/rebuild")
def rebuild(lecture_id):
    if find_lecture(lecture_id, ready=True)["status"] == "ready":
        store().update(lecture_id, status="queued")
        worker().wake.set()
    return "", 204


@bp.post("/lectures/<lecture_id>/bookmarks")
def add_bookmark(lecture_id):
    lecture, data = find_lecture(lecture_id, ready=True), body()
    at = data.get("at")
    if isinstance(at, bool) or not isinstance(at, (int, float)) or not 0 <= at <= lecture["duration"] + 1:
        abort(400, "at must be a time inside the lecture.")
    note = text(data, "text", 1000, "Write a note first.")
    return jsonify(id=store().add_bookmark(lecture_id, at, note), at=at, text=note), 201


@bp.delete("/lectures/<lecture_id>/bookmarks/<bookmark_id>")
def delete_bookmark(lecture_id, bookmark_id):
    find_lecture(lecture_id)
    if not store().delete_bookmark(lecture_id, bookmark_id):
        abort(404, "That note was already deleted.")
    return "", 204


@bp.post("/lectures/<lecture_id>/ask")
def ask(lecture_id):
    find_lecture(lecture_id, ready=True)
    question = text(body(), "question", 500, "Type a question first.")
    path = store().cache_path(lecture_id, "npy")
    store().bring_back(lecture_id, "npy", path)
    return jsonify(answer_question(question, lecture_id, sentences_of(store(), lecture_id), path=path))


@bp.get("/lectures/<lecture_id>/resources")
def resources(lecture_id):
    return jsonify(recommend(find_lecture(lecture_id, ready=True)["notes"]))


@bp.get("/lectures/<lecture_id>/export/<kind>")
def export(lecture_id, kind):
    lecture = find_lecture(lecture_id, ready=True)
    if kind not in MAKERS:
        abort(404)
    lecture["bookmarks"] = store().bookmarks(lecture_id)
    response = Response(MAKERS[kind](lecture, sentences_of(store(), lecture_id)), mimetype="text/plain; charset=utf-8")
    base = re.sub(r"[^\w\- ]", "", lecture["title"]).strip() or "lecture"
    response.headers.set("Content-Disposition", "attachment", filename=f"{base} {kind}".encode("ascii", "ignore").decode())
    return response


# --- review -----------------------------------------------------------------

@bp.post("/lectures/<lecture_id>/cards/<card_id>")
def review(lecture_id, card_id):
    lecture = find_lecture(lecture_id, ready=True)
    if card_id not in {c["id"] for c in lecture["notes"]["cards"]}:
        abort(404, "That card is no longer in this lecture.")
    knew = body().get("knew")
    if not isinstance(knew, bool):
        abort(400, "knew must be true or false.")
    streak = (lecture["cards"] or {}).get(card_id, {}).get("streak", 0)
    state = {"streak": streak + 1, "due": time.time() + INTERVALS[min(streak, len(INTERVALS) - 1)] * DAY} if knew \
        else {"streak": 0, "due": time.time()}
    store().set_card(lecture_id, card_id, state)
    store().log_review(g.user["id"], lecture_id, card_id, knew)
    return jsonify(state)


@bp.get("/review")
def review_deck():
    course_id, deck = request.args.get("course"), []
    for lecture in store().list(g.user["id"]):
        if course_id and lecture["course_id"] != course_id:
            continue
        deck += [c | {"lecture_id": lecture["id"], "lecture": lecture["title"]} for c in due_cards(lecture)]
    # Mixing lectures makes each answer harder to guess from the one before it.
    deck.sort(key=lambda c: c["id"])
    return jsonify(deck)


@bp.get("/dashboard")
def dashboard():
    lectures = store().list(g.user["id"])
    now, today = time.time(), date.today()
    week = store().reviews(g.user["id"], now - 7 * DAY)
    forecast = [0] * 14
    for lecture in lectures:
        states = lecture["cards"] or {}
        for card in (lecture["notes"] or {}).get("cards", []):
            days = (datetime.fromtimestamp(states.get(card["id"], {}).get("due", 0) or now).date() - today).days
            if days < 14:
                forecast[max(days, 0)] += 1
    courses = store().courses(g.user["id"])
    plan = build_plan(courses, lectures, store().reviews(g.user["id"]))
    return jsonify(
        lectures=[summary(x) for x in lectures], courses=courses,
        week={"answered": len(week), "knew": sum(r["knew"] for r in week)},
        forecast=[{"date": (today + timedelta(days=i)).isoformat(), "cards": n} for i, n in enumerate(forecast)],
        sessions=[s for s in plan if not s["done"]][:5])


# --- search --------------------------------------------------------------------

@bp.get("/search")
def search():
    query = " ".join(request.args.get("q", "").split())[:300]
    if len(query) < 2:
        abort(400, "Type at least two letters.")
    course_id = request.args.get("course")
    lectures = {x["id"]: x for x in store().list(g.user["id"]) if x["notes"] and (not course_id or x["course_id"] == course_id)}
    for lecture_id in lectures:
        store().bring_back(lecture_id, "npy", store().cache_path(lecture_id, "npy"))
    found = search_lectures(query, ((i, sentences_of(store(), i), store().cache_path(i, "npy")) for i in lectures))
    return jsonify(searched=len(lectures), results=[
        {**r, "title": lectures[r["id"]]["title"], "course_id": lectures[r["id"]]["course_id"]} for r in found])


# --- courses and planner ----------------------------------------------------------

@bp.get("/courses")
def list_courses():
    return jsonify(store().courses(g.user["id"]))


@bp.post("/courses")
def add_course():
    course_id = store().add_course(g.user["id"], text(body(), "name", 80, "Name the course."))
    return jsonify(find_course(course_id)), 201


@bp.patch("/courses/<course_id>")
def update_course(course_id):
    course, data, changes = find_course(course_id), body(), {}
    if "name" in data:
        changes["name"] = text(data, "name", 80, "Name the course.")
    if "exam_date" in data:
        if data["exam_date"]:
            try:
                exam = date.fromisoformat(str(data["exam_date"]))
            except ValueError:
                abort(400, "Enter the exam date as year-month-day.")
            if exam < date.today():
                abort(400, "That date has passed. Choose a day from today onwards.")
            changes["exam_date"] = exam.isoformat()
            if changes["exam_date"] != course["exam_date"]:
                changes["plan_start"] = date.today().isoformat()
        else:
            changes["exam_date"] = None
    if not changes:
        abort(400, "There is nothing to change.")
    store().update_course(course_id, **changes)
    return jsonify(find_course(course_id))


@bp.delete("/courses/<course_id>")
def delete_course(course_id):
    find_course(course_id)
    store().delete_course(course_id)
    return "", 204


def _plan():
    courses = store().courses(g.user["id"])
    return courses, build_plan(courses, store().list(g.user["id"]), store().reviews(g.user["id"]))


@bp.get("/planner")
def planner():
    courses, sessions = _plan()
    return jsonify(courses=courses, sessions=sessions, today=date.today().isoformat())


@bp.get("/planner.ics")
def planner_file():
    response = Response(to_ics(*_plan()), mimetype="text/calendar; charset=utf-8")
    response.headers.set("Content-Disposition", "attachment", filename="lecturyzer-plan.ics")
    return response
