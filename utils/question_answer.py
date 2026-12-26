"""Answers questions from the lecture, always pointing at the moment it was said."""
import math
import os
import re
from collections import Counter, OrderedDict

import numpy as np
import requests

from utils import llm
from utils.summarizer import CHATTER, DEFINITION, LEAD, tidy
from utils.text import content_stems, embed

NEARBY = 0.62
_cache = OrderedDict()  # lecture id -> (sentence count, vectors, semantic?)


def forget(lecture_id):
    _cache.pop(lecture_id, None)


def save_vectors(path, lecture_id, sentences):
    """Keep sentence vectors on disk so searching every lecture stays quick after a restart."""
    forget(lecture_id)
    vectors, semantic = _vectors(lecture_id, sentences)
    if semantic:
        with open(path, "wb") as f:
            np.save(f, vectors.astype(np.float16))


def _vectors(lecture_id, sentences, path=None):
    hit = _cache.get(lecture_id)
    if not hit and path and os.path.exists(path):
        saved = np.load(path, allow_pickle=False).astype(np.float32)
        if len(saved) == len(sentences) and embed(["ready"])[1]:
            hit = _cache[lecture_id] = (len(sentences), saved, True)
    if not hit or hit[0] != len(sentences):
        # Each sentence is matched together with its neighbours, so "it" and "this" keep their meaning.
        windows = [" ".join(s["text"] for s in sentences[max(0, i - 1):i + 2]) for i in range(len(sentences))]
        alone, semantic = embed([s["text"] for s in sentences])
        around, _ = embed(windows)
        hit = _cache[lecture_id] = (len(sentences), 0.6 * alone + 0.4 * around, semantic)
        while len(_cache) > 40:
            _cache.popitem(last=False)
    _cache.move_to_end(lecture_id)
    return hit[1], hit[2]


def _keyword_scores(asked, sentences):
    """Share of the question's meaning-bearing words each sentence covers, rarer words counting more."""
    docs = [set(content_stems(s["text"])) for s in sentences]
    seen = Counter(w for d in docs for w in d)
    weight = {w: math.log(1 + len(docs) / (1 + seen[w])) for w in set(asked)}
    total = sum(weight.values()) or 1
    return np.array([sum(weight[w] for w in d if w in weight) / total for d in docs]), any(seen[w] for w in asked)


def _fit(text, asked, defining=False):
    """Definitions of the thing asked about are good answers. Small talk and questions are not."""
    if text.endswith("?") or CHATTER.search(text):
        return -0.25
    m = DEFINITION.match(LEAD.sub("", text))
    if m and m["verb"].lower() in ("is", "are") and not re.match(r"(an?|the|when|how)\b", m["body"], re.I):
        return 0.0  # "Rubisco is slow" describes; "Rubisco is the enzyme that..." defines
    return (0.6 if defining else 0.2) if m and asked and set(content_stems(m["term"])) & set(asked) else 0.0


def search(question, lecture_id, sentences):
    asked = content_stems(question)
    defining = bool(re.match(r"\s*(what (is|are|does)|define|explain|meaning of)\b", question, re.I))
    vectors, semantic = _vectors(lecture_id, sentences)
    query, _ = embed([question])
    similarity = vectors @ query[0]
    keywords, any_known = _keyword_scores(asked, sentences)
    bonus = np.array([_fit(s["text"], asked, defining) for s in sentences])
    order = np.argsort(-(similarity + (0.2 if semantic else 0.45) * keywords + bonus))
    top = int(order[0])
    strong = similarity[top] >= 0.67 if semantic else False
    covered = strong or (any_known and keywords[top] >= 0.34 and (not semantic or similarity[top] >= 0.55))
    return order, covered, similarity, semantic


def answer_question(question, lecture_id, sentences, use_llm=True):
    order, covered, similarity, semantic_match = search(question, lecture_id, sentences)
    passages, used = [], set()
    for i in map(int, order[:8]):
        if i in used:
            continue
        span = [j for j in (i, i + 1) if j < len(sentences) and j not in used]
        used.update(span)
        passages.append({"text": " ".join(sentences[j]["text"] for j in span),
                         "start": sentences[i]["start"], "end": sentences[span[-1]]["end"]})
        if len(passages) == 6:
            break
    if not covered:
        # Say so, and offer the nearest moments only when they are plausibly related.
        near = semantic_match and similarity[int(order[0])] >= NEARBY
        return {"answer": None, "sources": passages[:2] if near else []}
    if use_llm and llm.enabled():
        try:
            result = llm.answer(question, passages)
            if result is None:
                return {"answer": None, "sources": []}
            return {"answer": result[0], "sources": [passages[i] for i in result[1]], "written_by": "model"}
        except (requests.RequestException, KeyError, ValueError) as exc:
            print(f"Language model unavailable, quoting the lecture instead: {type(exc).__name__}")
    best = sentences[int(order[0])]["text"]
    # A definition stands on its own; anything else reads better with the sentence that follows.
    text = best if _fit(best, content_stems(question)) > 0 else passages[0]["text"]
    return {"answer": tidy(text), "sources": passages[:3], "written_by": "recording"}


def search_lectures(query, lectures):
    """Best moments across many lectures. lectures: iterable of (id, sentences, path to saved vectors)."""
    asked, wanted, results = content_stems(query), query.lower().strip(), []
    vector, _ = embed([query])
    for lecture_id, sentences, path in lectures:
        vectors, semantic = _vectors(lecture_id, sentences, path)
        similarity = vectors @ vector[0]
        keywords, _ = _keyword_scores(asked, sentences)
        exact = np.array([wanted in s["text"].lower() for s in sentences])
        score = similarity + 0.2 * keywords + 0.15 * exact
        keep = exact | (keywords >= 0.6) | ((similarity >= 0.67) if semantic else np.zeros(len(sentences), bool))
        order, moments, near = np.argsort(-score), [], set()
        for i in map(int, order):
            if not keep[i] or len(moments) == 4:
                break
            if i in near:
                continue
            near.update((i - 1, i, i + 1))
            moments.append({"text": sentences[i]["text"], "start": sentences[i]["start"], "end": sentences[i]["end"]})
        if moments:
            results.append({"id": lecture_id, "score": float(score[order[0]]), "moments": moments})
    return sorted(results, key=lambda r: -r["score"])
