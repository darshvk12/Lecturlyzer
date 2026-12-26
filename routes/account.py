"""Sign up, sign in, recovery and settings."""
import io
import re
import secrets
import threading
import time
import zipfile

from flask import Blueprint, abort, g, jsonify, request, send_file, session
from werkzeug.security import check_password_hash, generate_password_hash

from routes.common import body, store, text, worker
from utils import hosted
from utils.exports import MAKERS
from utils.pipeline import remove_file, sentences_of

bp = Blueprint("account", __name__, url_prefix="/api/account")
PREFS = {"speed": (0.75, 1, 1.25, 1.5, 1.75, 2), "session": (10, 20, 40, 0)}
DEFAULTS = {"speed": 1, "session": 20}
TRIES, WINDOW = 8, 15 * 60
_failures, _lock = {}, threading.Lock()
# Checked when no account matches, so timing doesn't reveal which emails exist.
_NOBODY = generate_password_hash(secrets.token_hex(8))


def _guard(email):
    key = (request.remote_addr, email.lower())
    with _lock:
        recent = [t for t in _failures.get(key, []) if t > time.time() - WINDOW]
        _failures[key] = recent
        if len(_failures) > 5000:
            _failures.clear()
    if len(recent) >= TRIES:
        abort(429, "Too many attempts. Wait 15 minutes and try again.")
    return key


def _failed(key):
    with _lock:
        _failures.setdefault(key, []).append(time.time())


def _email(data):
    email = str(data.get("email") or "").strip()
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        abort(400, "Enter a full email address, like name@university.edu.")
    return email


def _password(value):
    if not isinstance(value, str) or len(value) < 10:
        abort(400, "Use at least 10 characters for the password.")
    if len(value) > 200:
        abort(400, "Keep the password under 200 characters.")
    return value


def _recovery_code():
    raw = "".join(secrets.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789") for _ in range(20))
    return "-".join(raw[i:i + 5] for i in range(0, 20, 5))


def _plain(code):
    return re.sub(r"[^A-Z0-9]", "", str(code or "").upper())


def sign_in(user):
    session.clear()
    session.permanent = True
    # Tied to the password, so changing it signs out every other browser.
    session.update(user=user["id"], key=user["password"][-16:])


def public(user):
    return {"name": user["name"], "email": user["email"], "prefs": DEFAULTS | user["prefs"], "created": user["created"]}


@bp.post("/signup")
def signup():
    data = body()
    name, email, password = text(data, "name", 80, "Enter your name."), _email(data), _password(data.get("password"))
    if store().user_by_email(email):
        abort(409, "There is already an account with this email. Log in instead.")
    allowed = hosted.limits()["signups_a_day"]
    if allowed and store().count_users(time.time() - 86400) >= allowed:
        abort(503, "This free copy has had many new accounts today. Try again tomorrow, or explore the live demo.")
    code = _recovery_code()
    user_id = store().add_user(email, name, generate_password_hash(password), generate_password_hash(_plain(code)))
    sign_in(store().user(user_id))
    return jsonify(recovery=code), 201


@bp.post("/login")
def login():
    data = body()
    email, password = str(data.get("email") or "").strip(), str(data.get("password") or "")
    key = _guard(email)
    user = store().user_by_email(email)
    if not check_password_hash(user["password"] if user else _NOBODY, password) or not user:
        _failed(key)
        abort(401, "That email and password don't match.")
    sign_in(user)
    return "", 204


@bp.post("/recover")
def recover():
    data = body()
    email, password = str(data.get("email") or "").strip(), _password(data.get("password"))
    key = _guard(email)
    user = store().user_by_email(email)
    if not check_password_hash(user["recovery"] if user else _NOBODY, _plain(data.get("code"))) or not user:
        _failed(key)
        abort(401, "That email and recovery code don't match.")
    code = _recovery_code()
    store().update_user(user["id"], password=generate_password_hash(password), recovery=generate_password_hash(_plain(code)))
    sign_in(store().user(user["id"]))
    return jsonify(recovery=code)


@bp.post("/logout")
def logout():
    session.clear()
    return "", 204


@bp.get("")
def me():
    return jsonify(public(g.user))


@bp.patch("")
def update():
    data, changes = body(), {}
    if "name" in data:
        changes["name"] = text(data, "name", 80, "Enter your name.")
    if "email" in data:
        changes["email"] = _email(data)
        other = store().user_by_email(changes["email"])
        if other and other["id"] != g.user["id"]:
            abort(409, "Another account uses this email.")
    if "prefs" in data:
        prefs = data["prefs"] if isinstance(data["prefs"], dict) else {}
        for name, value in prefs.items():
            if name not in PREFS or isinstance(value, bool) or value not in PREFS[name]:
                abort(400, "That setting isn't available.")
        changes["prefs"] = g.user["prefs"] | prefs
    if not changes:
        abort(400, "There is nothing to change.")
    store().update_user(g.user["id"], **changes)
    return jsonify(public(store().user(g.user["id"])))


def _confirm_password(data):
    key = _guard(g.user["email"])
    if not check_password_hash(g.user["password"], str(data.get("current") or "")):
        _failed(key)
        abort(403, "The current password isn't right.")


@bp.post("/password")
def password():
    data = body()
    new = _password(data.get("password"))
    _confirm_password(data)
    store().update_user(g.user["id"], password=generate_password_hash(new))
    sign_in(store().user(g.user["id"]))
    return "", 204


@bp.post("/recovery")
def new_recovery():
    _confirm_password(body())
    code = _recovery_code()
    store().update_user(g.user["id"], recovery=generate_password_hash(_plain(code)))
    return jsonify(recovery=code)


@bp.get("/export")
def export():
    out, used = io.BytesIO(), set()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for lecture in store().list(g.user["id"]):
            if not lecture["notes"]:
                continue
            folder = re.sub(r"[^\w\- ]", "", lecture["title"]).strip()[:60] or "Lecture"
            if folder in used:
                folder += f" {lecture['id'][:6]}"
            used.add(folder)
            lecture["bookmarks"] = store().bookmarks(lecture["id"])
            sentences = sentences_of(store(), lecture["id"])
            for kind, make in MAKERS.items():
                archive.writestr(f"{folder}/{kind}", make(lecture, sentences))
        archive.writestr("README.txt", "Notes, transcripts, captions and flashcards for each lecture in your Lecturyzer library.\n")
    out.seek(0)
    return send_file(out, mimetype="application/zip", as_attachment=True, download_name="lecturyzer-library.zip")


@bp.post("/delete")
def delete():
    _confirm_password(body())
    for lecture in store().list(g.user["id"]):
        store().delete(lecture["id"])
        if worker().current != lecture["id"]:
            remove_file(store().audio_path(lecture))
    store().delete_user(g.user["id"])
    session.clear()
    return "", 204
