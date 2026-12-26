"""Lecturyzer: turn lecture recordings into notes you can check against the audio."""
import mimetypes
import os
import re
import secrets
import threading
from datetime import timedelta

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, abort, g, jsonify, render_template, request, session
from werkzeug.exceptions import HTTPException

from routes import account, lectures, pages
from utils import hosted, text
from utils.pipeline import Worker
from utils.store import Store

LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
OPEN_API = {"/api/account/signup", "/api/account/login", "/api/account/recover", "/api/awake", "/api/demo", "/api/demo/ask", "/api/demo/resources"}

for ext, kind in {"m4a": "audio/mp4", "mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg",
                  "js": "text/javascript", "woff2": "font/woff2", "spec": "application/octet-stream"}.items():
    mimetypes.add_type(kind, f".{ext}")


def secret_key(data_dir):
    """From the environment, or made once and kept beside the data so sign-ins survive restarts."""
    if os.getenv("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(data_dir, "secret.key")
    try:
        with open(path, "x", encoding="ascii") as f:
            f.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    with open(path, encoding="ascii") as f:
        return f.read().strip()


def create_app(data_dir=None, start_worker=True):
    app = Flask(__name__)
    data_dir = data_dir or os.getenv("DATA_DIR") or os.path.join(app.root_path, "data")
    max_mb = hosted.limits()["mb"]
    store = Store(data_dir, os.getenv("DATABASE_URL"))
    worker = Worker(store)
    app.config.update(MAX_CONTENT_LENGTH=max_mb * 1024 * 1024, SECRET_KEY=secret_key(data_dir), SESSION_COOKIE_SAMESITE="Lax",
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SECURE=os.getenv("HTTPS") == "1",
                      PERMANENT_SESSION_LIFETIME=timedelta(days=30))
    app.extensions["lecturyzer"] = {"store": store, "worker": worker}
    if start_worker:
        worker.start()
        if hosted.on():  # load the search model while the first visitor is still reading
            threading.Thread(target=text.embed, args=(["ready"],), daemon=True).start()

    @app.before_request
    def protect():
        g.user = None
        if request.path.startswith("/static/"):
            return
        exposed = os.getenv("HOST", "127.0.0.1") not in ("127.0.0.1", "localhost", "::1")
        if not exposed and re.sub(r":\d+$", "", request.host) not in LOCAL_HOSTS:
            abort(403, "Open Lecturyzer at localhost.")
        # Other websites must not be able to act through a signed-in browser.
        origin = request.headers.get("Origin")
        if request.method not in ("GET", "HEAD") and origin and origin.split("://")[-1] != request.host \
                and origin not in hosted.site_addresses():
            abort(403, "Requests from other sites are not allowed.")
        if session.get("user"):
            user = store.user(session["user"])
            if user and secrets.compare_digest(user["password"][-16:], session.get("key", "")):
                g.user = user
            else:
                session.clear()
        if request.path.startswith("/api/") and not g.user and request.path not in OPEN_API:
            abort(401, "Log in to continue.")

    @app.context_processor
    def about_this_copy():
        return {"hosted": hosted.on()}

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: https://i.ytimg.com; style-src 'self' 'unsafe-inline'; "
            "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'")
        if (request.path.startswith("/api/") and not request.path.endswith(("/audio", "/spectrogram"))) or request.path.startswith("/app"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc):
        standard = not exc.description or exc.description == type(exc).description
        messages = {404: "That lecture doesn't exist. It may have been deleted.",
                    413: f"This file is over {max_mb} MB. Export it as MP3 and try again."}
        if request.path.startswith("/api/"):
            return jsonify(error=messages.get(exc.code, exc.description) if standard else exc.description), exc.code
        return render_template("site/error.html", code=exc.code, message=None if standard else exc.description), exc.code

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.exception("Unhandled error")
        if request.path.startswith("/api/"):
            return jsonify(error="Something went wrong on the server. Details are in its log."), 500
        return render_template("site/error.html", code=500, message=None), 500

    for module in (pages, account, lectures):
        app.register_blueprint(module.bp)
    return app


if __name__ == "__main__":
    from waitress import serve
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "5000"))
    print(f"Lecturyzer is running at http://{'localhost' if host == '127.0.0.1' else host}:{port}")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("Note: anyone who can reach this address can create an account. Put it behind HTTPS and set HTTPS=1.")
    serve(create_app(), host=host, port=port, threads=8, max_request_body_size=(hosted.limits()["mb"] + 1) * 1024 * 1024)
