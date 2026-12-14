"""Build the TV catalog for the site from TVmaze (no MovieLens data involved).

MovieLens has no TV ratings, so TV recommendations use content similarity rather than a
trained model. TVmaze's show index carries the metadata we need (genres, summary, language,
network, runtime, type, year, rating, popularity weight and poster image) and is licensed
CC BY-SA 4.0. This pulls the show index, keeps the most popular scripted/animation/
documentary shows with a poster, rating and genres, and writes docs/data/tv.json.

    python scripts/fetch_tv.py [n_shows]

Writes docs/data/tv.json and data/tv_meta.json (the unpublished text/network/cast/crew fields
used by scripts/build_bridge.py). Cast and crew come from TVmaze's per-show credits and are
cached in data/tvmaze_credits.json while a show's `updated` timestamp is unchanged. Every
show links back to TVmaze; derived TV data is shared under CC BY-SA 4.0.
"""
import html
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "tv.json"
META = ROOT / "data" / "tv_meta.json"
CREDITS = ROOT / "data" / "tvmaze_credits.json"
API = "https://api.tvmaze.com"
HEADERS = {"User-Agent": "movie-tv-recommender (https://github.com/KennedyJohnson/movie-tv-recommender)"}
TYPES = {"Scripted", "Animation", "Documentary"}
# TVmaze genre names mapped onto the MovieLens names the movie catalog uses, so one genre
# filter works across both.
GENRE_MAP = {"Science-Fiction": ["Sci-Fi"], "Music": ["Musical"], "Family": ["Children"],
             "Anime": ["Animation"], "Action & Adventure": ["Action", "Adventure"]}


def fetch_json(url):
    for attempt in range(6):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=45)
        except requests.RequestException:
            time.sleep(1 + attempt)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"TVmaze request failed: {url}")


def fetch_page(page):
    return fetch_json(f"{API}/shows?page={page}")


def credits_for(show):
    data = fetch_json(f"{API}/shows/{show['id']}?embed[]=cast&embed[]=crew") or {}
    embedded = data.get("_embedded") or {}
    cast = list(dict.fromkeys(c["person"]["id"] for c in embedded.get("cast", [])[:15]))
    crew = list(dict.fromkeys(c["person"]["id"] for c in embedded.get("crew", [])
                              if c.get("type") in {"Creator", "Director", "Writer", "Producer",
                                                   "Executive Producer", "Co-Executive Producer"}))
    return {"updated": show.get("updated"), "cast": cast, "crew": crew}


def main(n_shows="2500"):
    shows = []
    page = 0
    while True:
        # Fetch a small batch of pages at a time and stop at the first 404.
        pages = list(range(page, page + 8))
        with ThreadPoolExecutor(4) as pool:
            batch = list(pool.map(fetch_page, pages))
        done = False
        for p in batch:
            if p is None:
                done = True
                break
            shows.extend(p)
        if done:
            break
        page += len(pages)
        if page % 80 == 0:
            print(f"  scanned {page} pages, {len(shows):,} shows")
    print(f"Scanned {page} pages, {len(shows):,} shows in the TVmaze index")

    mapped = []
    for s in shows:
        if s.get("type") not in TYPES:
            continue
        if not s.get("image") or not (s.get("image") or {}).get("medium"):
            continue
        if not s.get("premiered") or not isinstance(s.get("rating"), dict) or s["rating"].get("average") is None:
            continue
        if not (s.get("weight") or 0) > 0:
            continue
        if "Adult" in (s.get("genres") or []):
            continue
        genres = list(dict.fromkeys(
            m for g in (s.get("genres") or []) for m in GENRE_MAP.get(g, [g])))
        if not genres:
            continue
        mapped.append((s, genres))

    mapped.sort(key=lambda pair: (pair[0].get("weight") or 0, pair[0]["rating"]["average"],
                                  pair[0].get("premiered") or ""), reverse=True)
    chosen = mapped[:int(n_shows)]
    print(f"{len(chosen):,} shows selected from {len(mapped):,} eligible")

    cache = json.loads(CREDITS.read_text()) if CREDITS.exists() else {}
    todo = [s for s, _ in chosen if (cache.get(str(s["id"])) or {}).get("updated") != s.get("updated")]
    print(f"Fetching cast/crew for {len(todo):,} shows ({len(chosen) - len(todo):,} cached)")
    if todo:
        CREDITS.parent.mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            for n, (s, entry) in enumerate(zip(todo, pool.map(credits_for, todo)), 1):
                cache[str(s["id"])] = entry
                if n % 100 == 0:
                    print(f"  credits {n:,}/{len(todo):,}")
                    CREDITS.write_text(json.dumps(cache))
        CREDITS.write_text(json.dumps(cache))

    out, meta = [], []
    for s, genres in chosen:
        first = s.get("premiered") or ""
        summary = html.unescape(re.sub(r"<[^>]+>", " ", s.get("summary") or ""))
        summary = re.sub(r"\s+", " ", summary).strip()
        out.append({
            "id": s["id"],
            "title": s["name"],
            "year": int(first[:4]) if first[:4].isdigit() else None,
            "genres": genres,
            "tvmaze": s["id"],
            "imdb": (s.get("externals") or {}).get("imdb") or None,
            "poster": s["image"]["medium"],
            "n": int(s.get("weight") or 0),
            "avg": round(s["rating"]["average"] / 2, 2),  # TVmaze rates out of 10
        })
        network = (s.get("network") or {}).get("name") or (s.get("webChannel") or {}).get("name") or ""
        meta.append({
            "id": s["id"],
            "genres": genres,
            "summary": summary,
            "language": s.get("language") or "",
            "network": network,
            "runtime": s.get("runtime") or 0,
            "type": s.get("type") or "",
            "year": out[-1]["year"],
            "cast": cache.get(str(s["id"]), {}).get("cast", []),
            "crew": cache.get(str(s["id"]), {}).get("crew", []),
        })
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, OUT)
    META.parent.mkdir(exist_ok=True)
    META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(out):,} shows to {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
