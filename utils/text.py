"""Shared text helpers: sentences, stop words, and sentence vectors."""
import re
import threading
import zlib

import numpy as np

from utils import hosted

STOP = set("""a about above after again against all almost along already also although always am among an and another any
anybody anyone anything are aren't around as at away back be became because become been before being below best better
between both but by call called came can can't cannot come comes could couldn't course did didn't different do does
doesn't doing don't done down during each easy either else end enough especially etc even ever every everybody everyone
everything exactly example fact far few final finally find first five for four found from full further gave general
get gets getting give given gives go goes going gone good got great had hadn't half hard has hasn't have haven't having
he hello help her here here's hers herself hi high him himself his how however i i'd i'll i'm i've idea if important in
increasing instead interesting into is isn't it it's its itself just keep kind know known last later lead least left less let
let's like likely little long look looking lot made main make makes making many matter matters may maybe me mean means
might mind more most mostly move much must my myself name near need needs never new next no none nor not nothing now
number of off often oh ok okay old on once one ones only or other others our ours ourselves out over own part particular
particularly perhaps piece pieces please point possible pretty probably put question quite rather real really reason
remember right roughly said same saw say saying says second see seen set several shall she should shouldn't show shows
simply since single six small so some someone something sometimes soon sort start started still such sure take taken
takes talk talking tell ten than thank thanks that that's the their them themselves then there there's therefore these
they they're thing things think third this those though three through thus time times to today together tomorrow tonight
too took top toward try trying turn turning two type types under until up upon us use used useful uses using usually
very want wants was wasn't way ways we we'll we're we've welcome well went were weren't what what's whatever when where
whether which while who whole whom whose why will with within without won't word words work works would wouldn't yes yet
you you'd you'll you're you've your yours yourself yourselves zero hour hours minute minutes day days week weeks month
months year years evening morning afternoon friday monday tuesday wednesday thursday saturday sunday lecture class
everyone's able actually basically currently later lower higher bigger larger smaller percent hundred thousand million
twenty thirty forty fifty sixty seventy eighty ninety eighteen nineteen kept bring bringing explain describe believe
happen happens happened understand feel feels simple works remembered close write apply choose chose learned ran
cut stop follow follows following include includes problem problems process processes technique techniques method methods
student students result results session sessions people person topic topics chapter chapters slide slides plan structure
stage stages step steps case cases level levels schedule material experiment classroom professor teacher finding findings
pattern roughly similar various certain known night score scores practice sitting study studying""".split())
ABBREV = {"dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e.", "vs.", "etc.", "st.", "fig.", "no.", "approx."}
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def tokens(text):
    return [t.lower().replace("’", "'") for t in TOKEN.findall(text)]


def stem(word):
    """Fold plurals and a few common endings, so 'memories' matches 'memory'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def content_stems(text):
    return [stem(t) for t in tokens(text) if t not in STOP and len(t) > 1]


def split_sentences(words, max_words=55):
    """Group [word, time] pairs into sentences that know when they were said."""
    sentences, current = [], []

    def flush():
        if current:
            sentences.append({"i": len(sentences), "start": current[0][1], "words": list(current),
                              "text": " ".join(w for w, _ in current)})
            current.clear()

    for i, (word, at) in enumerate(words):
        if current and at - current[-1][1] > 4 and len(current) > 3:
            flush()
        current.append([word, at])
        ends = word[-1] in "?!。？！।" or (word[-1] == "." and word.lower() not in ABBREV and not re.fullmatch(r"[A-Z]\.", word))
        if ends or len(current) >= max_words:
            flush()
    flush()
    for s, following in zip(sentences, sentences[1:] + [None]):
        last = s["words"][-1][1] + 0.8
        s["end"] = round(min(last, following["start"]) if following else last, 2)
    return sentences


_embedder = None
_embedder_failed = False
_lock = threading.Lock()


def _hashed(texts):
    """Offline fallback: hashed bag of words."""
    out = np.zeros((len(texts), 512), np.float32)
    for row, text in zip(out, texts):
        for t in content_stems(text):
            row[zlib.crc32(t.encode()) % 512] += 1
    return out


def embed(texts):
    """Unit vectors, plus whether they come from the semantic model."""
    global _embedder, _embedder_failed
    semantic = False
    with _lock:
        if _embedder is None and not _embedder_failed:
            try:
                from fastembed import TextEmbedding
                _embedder = TextEmbedding("BAAI/bge-small-en-v1.5", threads=1 if hosted.on() else None)
            except Exception as exc:  # offline on first run, usually
                _embedder_failed = True
                print(f"Semantic model unavailable, matching on words instead: {exc}")
        if _embedder is not None:
            vectors = np.array(list(_embedder.embed(texts, batch_size=8 if hosted.on() else 32)), np.float32)
            semantic = True
        else:
            vectors = _hashed(texts)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms), semantic
