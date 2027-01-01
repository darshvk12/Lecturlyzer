"""Turns timed sentences into notes: chapters, key points, terms, flashcards and a quiz.

Everything is chosen from what was actually said and keeps its timestamp, so nothing is invented.
"""
import hashlib
import random
import re
from collections import Counter, defaultdict

import numpy as np

from utils.text import STOP, content_stems, embed, stem, tokens

CUES = re.compile(r"\b(important|key|remember|means?|defined|called|because|therefore|shows?|found|reason|result|"
                  r"must|never|always|main|crucial|essential|in summary|in short)\b", re.I)
DANGLING = re.compile(r"^(and |but |so |or )?(this|that|these|those|it|they|he|she|there|here|such|which|if you)\b", re.I)
CHATTER = re.compile(r"\b(welcome|see you|thank you|thanks|good (morning|afternoon|evening)|next (week|time|lecture)|"
                     r"let's (start|begin|move|turn|look)|let me|today we|any questions|by the end)\b", re.I)
TURN = re.compile(r"^(so |now|okay|ok|let's|next|the (first|second|third|fourth|next|last|final) |moving on|finally|let me)", re.I)
LEAD = re.compile(r"^(?:so|now|and|but|well|okay|then)\b,?\s+", re.I)
DEFINITION = re.compile(
    r"^(?P<term>[^,.;:?]{2,48}?)\s+(?P<verb>means|refers to|is defined as|are defined as|is known as|is|are)\s+(?P<body>.{18,})$", re.I)


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def tidy(text):
    text = LEAD.sub("", text.strip())
    return text[:1].upper() + text[1:]


def key_terms(sentences, limit=16):
    """Phrases the lecturer keeps returning to, with every moment they come up."""
    seen, surface, home = Counter(), defaultdict(Counter), defaultdict(set)
    for s in sentences:
        for piece in re.split(r"[,.;:?!()\"]", s["text"]):
            run = []
            for word in re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*", piece) + [""]:
                low = word.lower().replace("’", "'")
                if low and low not in STOP and not low.isdigit() and len(low) > 2:
                    run.append(word)
                    continue
                for n in (1, 2, 3):
                    for i in range(len(run) - n + 1):
                        gram = run[i:i + n]
                        key = tuple(stem(g.lower()) for g in gram)
                        seen[key] += 1
                        surface[key][" ".join(gram)] += 1
                        home[key].add(s["i"])
                run = []
    scores = {}
    for key, count in seen.items():
        if count < 2 or (len(key) == 1 and len(key[0]) < 4):
            continue
        scores[key] = count * (1, 1.9, 2.3)[len(key) - 1] * (1 + 0.1 * len(home[key]))
    chosen = []
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        joined = f" {' '.join(key)} "
        if any(joined in f" {' '.join(k)} " and seen[key] <= seen[k] * 1.6 for k in scores if len(k) > len(key)):
            continue
        if any(f" {' '.join(k)} " in joined and len(k) > 1 for k in chosen):
            continue
        chosen.append(key)
        if len(chosen) == limit:
            break
    terms = []
    for key in chosen:
        forms = surface[key]
        name = forms.most_common(1)[0][0]
        # Keep capitals only for names, which are capitalised every time.
        if any(f[0].islower() for f in forms) or (len(forms) == 1 and not _is_name(name, sentences)):
            name = name.lower()
        terms.append({"name": name, "count": seen[key], "at": _mentions(key, sentences)})
    return terms


def _is_name(name, sentences):
    return any(re.search(rf"[\w,]\s+{re.escape(name)}\b", s["text"]) for s in sentences)


def _mentions(key, sentences):
    times = []
    for s in sentences:
        words = [(stem(re.sub(r"^\W+|\W+$", "", w).lower()), t) for w, t in s["words"]]
        for i in range(len(words) - len(key) + 1):
            if tuple(w for w, _ in words[i:i + len(key)]) == key:
                times.append(words[i][1])
    return times


def split_chapters(sentences, vectors):
    """Best split into topically tight stretches (dynamic programming over sentence vectors)."""
    n = len(sentences)
    minutes = (sentences[-1]["end"] - sentences[0]["start"]) / 60
    k = int(np.clip(round(2.2 * max(minutes, 0.1) ** 0.5), 1, 14))
    shortest = 3
    k = min(k, max(1, n // (shortest + 1)))
    if k == 1:
        return [(0, n)]
    total = np.vstack([np.zeros(vectors.shape[1]), np.cumsum(vectors, axis=0)])
    turn = np.array([0.45 if TURN.match(s["text"]) else 0.0 for s in sentences] + [0.0])
    ideal = n / k
    best = np.full((k + 1, n + 1), np.inf)
    back = np.zeros((k + 1, n + 1), int)
    best[0, 0] = 0
    for j in range(shortest, n + 1):
        starts = np.arange(0, j - shortest + 1)
        length = j - starts
        spread = length - ((total[j] - total[starts]) ** 2).sum(1) / length
        cost = spread + 0.12 * ideal * np.log(length / ideal) ** 2 - turn[starts]
        for c in range(1, k + 1):
            options = best[c - 1, starts] + cost
            pick = int(np.argmin(options))
            best[c, j], back[c, j] = options[pick], pick
    while not np.isfinite(best[k, n]):
        k -= 1
    bounds, j = [], n
    for c in range(k, 0, -1):
        i = int(back[c, j])
        bounds.append((i, j))
        j = i
    return bounds[::-1]


def rank_sentences(sentences, vectors, terms):
    """How much each sentence would be worth writing down."""
    centre = vectors.mean(0)
    centrality = vectors @ (centre / (np.linalg.norm(centre) or 1))
    centrality = (centrality - centrality.min()) / (np.ptp(centrality) or 1)
    weights = {stem(w): 1 / (i + 3) for i, t in reversed(list(enumerate(terms))) for w in tokens(t["name"])}
    scores = []
    for s, c in zip(sentences, centrality):
        count = len(s["words"])
        score = c + 1.4 * sum(weights.get(w, 0) for w in set(content_stems(s["text"])))
        score += 0.3 * bool(CUES.search(s["text"]))
        score -= 0.7 * bool(DANGLING.match(s["text"])) + 1.2 * bool(CHATTER.search(s["text"]))
        score -= 0.8 * s["text"].endswith("?") + 0.6 * (count < 7) + 0.3 * (count < 10) + 0.4 * (count > 38)
        scores.append(float(score))
    return np.array(scores)


def pick(indices, scores, vectors, count):
    """Highest-scoring sentences that don't repeat each other, back in spoken order."""
    chosen, pool = [], [i for i in indices if scores[i] > 0] or [max(indices, key=lambda i: scores[i])]
    while pool and len(chosen) < count:
        value = [scores[i] - 0.9 * max((float(vectors[i] @ vectors[c]) for c in chosen), default=0) for i in pool]
        chosen.append(pool.pop(int(np.argmax(value))))
    return sorted(chosen)


def chapter_title(text, others, terms, used):
    """The key term most particular to this stretch of the lecture."""
    here, rest = f" {' '.join(content_all(text))} ", f" {' '.join(content_all(others))} "
    ranked = []
    for order, t in enumerate(terms):
        needle = f" {' '.join(stem(w) for w in tokens(t['name']))} "
        inside = here.count(needle)
        if inside > 1 or (inside and order < 4):
            ranked.append((inside ** 1.2 / (inside + rest.count(needle) + 1) * (1 + 0.25 * needle.strip().count(" "))
                           - order * 0.01, t["name"]))
    ranked = [name for _, name in sorted(ranked, reverse=True) if name not in used]
    if not ranked:
        common = [w for w, _ in Counter(t for t in tokens(text) if t not in STOP and len(t) > 4).most_common(4) if w not in used]
        ranked = common[:1]
    if not ranked:
        return None
    used.add(ranked[0])
    title = ranked[0]
    if len(ranked) > 1 and not set(tokens(ranked[1])) & set(tokens(title)) and len(title) + len(ranked[1]) < 34:
        used.add(ranked[1])
        title += " and " + ranked[1]
    return title[:1].upper() + title[1:]


def content_all(text):
    return [stem(t) for t in tokens(text)]


def find_definitions(sentences, terms):
    known = {" ".join(stem(w) for w in tokens(t["name"])) for t in terms}
    found, used = [], set()
    for s in sentences:
        m = DEFINITION.match(LEAD.sub("", s["text"]))
        if not m or CHATTER.search(s["text"]):
            continue
        term = re.sub(r"^(the|an|a)\s+", "", m["term"].strip(), flags=re.I)
        key = " ".join(stem(w) for w in tokens(term))
        body = m["body"].strip()
        if DANGLING.match(term) or not content_stems(term) or len(term.split()) > 4 or key in used:
            continue
        if len(body.split()) < 4 or (m["verb"].lower() in ("is", "are") and len(body.split()) < 6):
            continue
        if m["verb"].lower() in ("is", "are") and not (key in known and re.match(r"(an?|the|one of|when|how)\b", body, re.I)):
            continue
        used.add(key)
        found.append({"term": term if _is_name(term, sentences) and term[0].isupper() and term.lower() not in known else term.lower(),
                      "asked": re.sub(r"^(The|An|A)\b", lambda a: a[0].lower(), m["term"].strip()) if m["term"].strip().lower() != term.lower() else None,
                      "body": body[:1].upper() + body[1:], "at": s["start"], "i": s["i"]})
    return found


def _blank(text, term):
    pattern = r"\b" + r"\s+".join(re.escape(w) for w in term.split()) + r"(?:e?s)?\b"
    hits = re.findall(pattern, text, flags=re.I)
    return re.sub(pattern, "_____", text, flags=re.I) if len(hits) == 1 else None


def _id(*parts):
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def practice(sentences, scores, terms, definitions):
    """Flashcards and multiple-choice questions, all answerable from the recording."""
    names = [t["name"] for t in terms]
    cards = [{"id": _id("def", d["term"]), "front": f"What is meant by “{d['term']}”?", "back": d["body"], "at": d["at"]}
             for d in definitions]
    cloze, per_term, taken = [], Counter(), {d["i"] for d in definitions}
    for i in np.argsort(-scores):
        s = sentences[int(i)]
        if s["i"] in taken or not 8 <= len(s["words"]) <= 32 or scores[i] <= 0 or CHATTER.search(s["text"]):
            continue
        for name in sorted(names, key=lambda x: (per_term[x], -len(x.split()))):
            blank = _blank(tidy(s["text"]), name)
            if blank and per_term[name] < 2:
                cloze.append({"text": blank, "answer": name, "at": s["start"]})
                per_term[name] += 1
                break
        if len(cloze) >= 14:
            break
    for c in cloze[:max(4, 16 - len(cards))]:
        cards.append({"id": _id("cloze", c["text"]), "front": c["text"], "back": c["answer"][:1].upper() + c["answer"][1:], "at": c["at"]})

    quiz = []
    if len(names) >= 4:
        asks = [(f"Which term fits this description? {d['body']}", d["term"], d["at"]) for d in definitions]
        asks += [(c["text"], c["answer"], c["at"]) for c in cloze]
        for prompt, answer, at in asks[:12]:
            rng = random.Random(prompt)
            said = set(content_stems(prompt)) | set(content_stems(answer))
            wrong = [n for n in names if not set(content_stems(n)) & said]
            rng.shuffle(wrong)
            wrong.sort(key=lambda n: abs(len(n.split()) - len(answer.split())))
            if len(wrong) < 3:
                continue
            options = wrong[:3] + [answer]
            rng.shuffle(options)
            quiz.append({"prompt": prompt, "options": options, "answer": options.index(answer), "at": at})
    return sorted(cards, key=lambda c: c["at"]), quiz


def suggest_questions(definitions, terms):
    asks = [f"What is {d['asked'] or d['term']}?" for d in definitions[:3]]
    defined = {d["term"] for d in definitions[:3]}
    asks += [f"What did the lecturer say about {t['name']}?" for t in terms if t["name"] not in defined]
    return list(dict.fromkeys(asks))[:5]


def make_notes(sentences, vectors=None):
    if vectors is None:
        vectors, _ = embed([s["text"] for s in sentences])
    terms = key_terms(sentences)
    scores = rank_sentences(sentences, vectors, terms)
    bounds, used, chapters = split_chapters(sentences, vectors), set(), []
    for n, (a, b) in enumerate(bounds):
        text = " ".join(s["text"] for s in sentences[a:b])
        others = " ".join(s["text"] for s in sentences[:a] + sentences[b:])
        minutes = (sentences[b - 1]["end"] - sentences[a]["start"]) / 60
        points = pick(range(a, b), scores, vectors, int(np.clip(round(1.5 + minutes * 1.2), 2, 7)))
        chapters.append({
            "title": chapter_title(text, others, terms, used) or f"Part {n + 1}",
            "start": sentences[a]["start"], "end": sentences[b - 1]["end"], "first": a, "last": b - 1,
            "points": [{"text": tidy(sentences[i]["text"]), "start": sentences[i]["start"], "end": sentences[i]["end"]} for i in points],
        })
    for c, following in zip(chapters, chapters[1:]):
        c["end"] = following["start"]
    top = pick(range(len(sentences)), scores, vectors, 3)
    definitions = find_definitions(sentences, terms)
    cards, quiz = practice(sentences, scores, terms, definitions)
    return {
        "overview": [{"text": tidy(sentences[i]["text"]), "start": sentences[i]["start"], "end": sentences[i]["end"]} for i in top],
        "chapters": chapters, "terms": terms, "cards": cards, "quiz": quiz,
        "questions": suggest_questions(definitions, terms), "written_by": "recording",
    }
