"""Places to learn more. Real videos with a YouTube key; honest search links without one."""
import html
import os
from urllib.parse import quote_plus

import requests


def search_videos(topic, count=3):
    response = requests.get("https://www.googleapis.com/youtube/v3/search", timeout=10, params={
        "part": "snippet", "q": f"{topic} explained lecture", "type": "video", "maxResults": count,
        "safeSearch": "strict", "videoEmbeddable": "true", "key": os.environ["YOUTUBE_API_KEY"]})
    response.raise_for_status()
    return [{
        "title": html.unescape(item["snippet"]["title"]), "channel": html.unescape(item["snippet"]["channelTitle"]),
        "thumbnail": item["snippet"]["thumbnails"]["medium"]["url"],
        "url": f"https://www.youtube.com/watch?v={quote_plus(item['id']['videoId'])}",
    } for item in response.json().get("items", []) if item.get("id", {}).get("videoId")]


def recommend(notes, videos=True):
    topics, note = [], None
    for term in notes["terms"][:6]:
        # The runner-up term gives a bare word like "retrieval" its context.
        name = term["name"]
        context = next((t["name"] for t in notes["terms"] if t["name"] != name), "")
        query = name if " " in name else f"{name} {context}".strip()
        entry = {"topic": name, "videos": [], "links": [
            {"site": "YouTube", "url": f"https://www.youtube.com/results?search_query={quote_plus(query + ' explained')}"},
            {"site": "Khan Academy", "url": f"https://www.khanacademy.org/search?page_search_query={quote_plus(name)}"},
            {"site": "Wikipedia", "url": f"https://en.wikipedia.org/w/index.php?search={quote_plus(query)}"},
            {"site": "Google Scholar", "url": f"https://scholar.google.com/scholar?q={quote_plus(query)}"},
        ]}
        if videos and os.getenv("YOUTUBE_API_KEY") and len(topics) < 4 and note is None:
            try:
                entry["videos"] = search_videos(query)
            except (requests.RequestException, KeyError, ValueError) as exc:
                # Never print the exception itself: its URL contains the key.
                print(f"YouTube search failed: {type(exc).__name__}")
                note = "YouTube didn't return videos. Check YOUTUBE_API_KEY and its daily quota. Search links still work."
        topics.append(entry)
    return {"topics": topics, "note": note, "has_key": not videos or bool(os.getenv("YOUTUBE_API_KEY"))}
