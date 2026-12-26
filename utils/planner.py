"""Works back from each exam: three passes over every lecture, each closer to the day."""
from datetime import date, datetime, timedelta

PASSES = ((0.35, "First pass"), (0.70, "Second pass"), (0.93, "Final check"))


def day_of(timestamp):
    return datetime.fromtimestamp(timestamp).date()


def build_plan(courses, lectures, reviews, today=None):
    """Sessions for every course with an exam ahead. Dates are fixed once an exam is set, so they don't drift."""
    today = today or date.today()
    reviewed = {}
    for r in reviews:
        reviewed.setdefault(r["lecture_id"], set()).add(day_of(r["at"]))
    sessions = []
    for course in courses:
        if not course["exam_date"]:
            continue
        exam = date.fromisoformat(course["exam_date"])
        if exam < today:
            continue
        mine = sorted((l for l in lectures if l["course_id"] == course["id"] and l["status"] == "ready"), key=lambda l: l["created"])
        for order, lecture in enumerate(mine):
            start = max(date.fromisoformat(course["plan_start"]), day_of(lecture["created"]))
            window = max((exam - start).days, 0)
            days = []
            for fraction, name in PASSES:
                # Stagger lectures so one day doesn't collect them all.
                at = window * fraction + (order / max(len(mine), 1) - 0.5) * min(window * 0.2, 6)
                day = start + timedelta(days=round(min(max(at, 0), max(window - 1, 0))))
                if days and day <= days[-1][0]:
                    continue
                days.append((day, name))
            for i, (day, name) in enumerate(days):
                until = days[i + 1][0] if i + 1 < len(days) else exam + timedelta(days=1)
                done = any(day <= d < until for d in reviewed.get(lecture["id"], ()))
                sessions.append({"date": day.isoformat(), "pass": name, "done": done, "missed": not done and day < today,
                                 "lecture_id": lecture["id"], "title": lecture["title"],
                                 "course_id": course["id"], "course": course["name"]})
    return sorted(sessions, key=lambda s: (s["date"], s["course"], s["title"]))


def to_ics(courses, sessions):
    clean = lambda t: t.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", " ").replace("\r", " ")
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Lecturyzer//Planner//EN"]
    events = [(s["date"], f"{s['pass']}: {s['title']} ({s['course']})", f"{s['lecture_id']}-{s['date']}") for s in sessions if not s["done"]]
    events += [(c["exam_date"], f"Exam: {c['name']}", f"exam-{c['id']}") for c in courses if c["exam_date"]]
    for day, title, uid in events:
        begin = date.fromisoformat(day)
        lines += ["BEGIN:VEVENT", f"UID:{uid}@lecturyzer", f"DTSTAMP:{stamp}", f"DTSTART;VALUE=DATE:{begin:%Y%m%d}",
                  f"DTEND;VALUE=DATE:{begin + timedelta(days=1):%Y%m%d}", f"SUMMARY:{clean(title)}", "END:VEVENT"]
    return "\r\n".join(lines + ["END:VCALENDAR", ""])
