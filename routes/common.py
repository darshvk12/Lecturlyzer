"""Helpers shared by the routes."""
from flask import abort, current_app, g, request


def store():
    return current_app.extensions["lecturyzer"]["store"]


def worker():
    return current_app.extensions["lecturyzer"]["worker"]


def body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        abort(400, "Expected a JSON object.")
    return data


def text(data, key, limit, missing):
    value = " ".join(str(data.get(key) or "").split())
    if not value:
        abort(400, missing)
    if len(value) > limit:
        abort(400, f"Keep it under {limit} characters.")
    return value


def find_lecture(lecture_id, ready=False):
    """A lecture the signed-in person owns. Someone else's looks exactly like one that doesn't exist."""
    lecture = store().get(lecture_id)
    if not lecture or lecture["user_id"] != g.user["id"]:
        abort(404)
    if ready and not lecture["notes"]:
        abort(409, "This lecture is still being processed.")
    return lecture


def find_course(course_id):
    course = next((c for c in store().courses(g.user["id"]) if c["id"] == course_id), None)
    if not course:
        abort(404, "That course doesn't exist. It may have been deleted.")
    return course
