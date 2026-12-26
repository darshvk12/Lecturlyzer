"""Notes, transcripts, captions and flashcards as files."""
import csv
import io

from utils.summarizer import clock


def export_markdown(lecture, sentences):
    notes = lecture["notes"]
    lines = [f"# {lecture['title']}", "", *(f"> {p['text']}" for p in notes["overview"]), ""]
    for c in notes["chapters"]:
        lines += [f"## {c['title']} ({clock(c['start'])})", "", *(f"- {p['text']} [{clock(p['start'])}]" for p in c["points"]), ""]
    if notes["terms"]:
        lines += ["## Key terms", "", *(f"- {t['name']} ({', '.join(clock(a) for a in t['at'][:8])})" for t in notes["terms"]), ""]
    if lecture.get("bookmarks"):
        lines += ["## My notes", "", *(f"- [{clock(b['at'])}] {b['text']}" for b in lecture["bookmarks"]), ""]
    return "\n".join(lines)


def export_text(lecture, sentences):
    parts, by_first = [lecture["title"], ""], {c["first"]: c["title"] for c in lecture["notes"]["chapters"]}
    for s in sentences:
        if s["i"] in by_first:
            parts += ["", f"{by_first[s['i']]} ({clock(s['start'])})", ""]
        parts.append(s["text"])
    return "\n".join(parts) + "\n"


def export_srt(lecture, sentences):
    def stamp(seconds):
        ms = round(seconds * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    blocks = []
    for s in sentences:
        for i in range(0, len(s["words"]), 12):
            part = s["words"][i:i + 12]
            end = s["words"][i + 12][1] if i + 12 < len(s["words"]) else s["end"]
            blocks.append(f"{len(blocks) + 1}\n{stamp(part[0][1])} --> {stamp(max(end, part[0][1] + .3))}\n{' '.join(w for w, _ in part)}\n")
    return "\n".join(blocks)


def export_cards(lecture, sentences):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    # A leading = + - @ would run as a formula if the file is opened in a spreadsheet.
    safe = lambda text: "'" + text if text[:1] in "=+-@" else text
    for c in lecture["notes"]["cards"]:
        writer.writerow([safe(c["front"]), safe(c["back"])])
    return out.getvalue()


MAKERS = {"notes.md": export_markdown, "transcript.txt": export_text, "captions.srt": export_srt, "flashcards.csv": export_cards}
