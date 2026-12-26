"""The public website and the shell the app runs in."""
from flask import Blueprint, Response, g, redirect, render_template, request

bp = Blueprint("pages", __name__)
SITE = {"/": "home", "/features": "features", "/how-it-works": "how", "/who-its-for": "who", "/demo": "demo", "/about": "about",
        "/help": "help", "/contact": "contact", "/privacy": "privacy", "/terms": "terms"}
ENTRY = {"/login": "login", "/signup": "signup", "/recover": "recover"}


def site_page():
    return render_template(f"site/{SITE[request.path]}.html")


def entry_page():
    if g.user:
        return redirect("/app")
    return render_template("site/entry.html", kind=ENTRY[request.path])


for path, name in SITE.items():
    bp.add_url_rule(path, name, site_page)
for path, name in ENTRY.items():
    bp.add_url_rule(path, name, entry_page)


@bp.get("/app")
@bp.get("/app/<path:rest>")
def app_page(rest=""):
    if not g.user:
        return redirect("/login?next=" + request.path)
    return render_template("app.html", user=g.user)


@bp.get("/lecture/<lecture_id>")
def old_lecture(lecture_id):
    return redirect(f"/app/lecture/{lecture_id}" if lecture_id.isalnum() else "/app")


@bp.get("/health")
def health():
    return {"status": "ok"}


@bp.get("/api/awake")
def awake():
    """The website calls this when it opens, so a sleeping server is up by the time someone needs it."""
    return {"awake": True}


@bp.get("/robots.txt")
def robots():
    return Response("User-agent: *\nDisallow: /app\nDisallow: /api\n", mimetype="text/plain")
