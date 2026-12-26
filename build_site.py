"""Write the website and app screens as plain files, for a static host such as Vercel. The API runs elsewhere.

    python build_site.py public
"""
import os
import shutil
import sys

from flask import Flask, g, render_template

from routes import pages

out = sys.argv[1] if len(sys.argv) > 1 else "public"
app = Flask(__name__)
app.register_blueprint(pages.bp)
app.context_processor(lambda: {"hosted": True})


@app.before_request
def nobody():
    g.user = None


def write(name, html):
    with open(os.path.join(out, f"{name}.html"), "w", encoding="utf-8") as f:
        f.write(html)


shutil.rmtree(os.path.join(out, "static"), ignore_errors=True)
shutil.copytree("static", os.path.join(out, "static"), ignore=shutil.ignore_patterns("*.npy"))
client = app.test_client()
for path in [*pages.SITE, *pages.ENTRY]:
    response = client.get(path)
    assert response.status_code == 200, path
    write(path.strip("/") or "index", response.get_data(as_text=True))
with app.test_request_context("/app"):
    g.user = None
    write("app", render_template("app.html", user=None))
    write("404", render_template("site/error.html", code=404, message=None))
shutil.copyfile(os.path.join("static", "favicon.svg"), os.path.join(out, "favicon.svg"))
with open(os.path.join(out, "robots.txt"), "w", encoding="ascii") as f:
    f.write(client.get("/robots.txt").get_data(as_text=True))
print(f"Wrote {len(pages.SITE) + len(pages.ENTRY) + 2} pages to {out}")
