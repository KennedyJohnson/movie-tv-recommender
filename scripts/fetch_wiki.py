"""Fetch Wikidata facts and Wikipedia lead summaries for the movie and TV catalogs.

Maps IMDb ids to Wikidata items (P345), pulls structured facts (genres, cast, crew, country,
languages, original broadcaster) as Wikidata QIDs, and fetches each item's English Wikipedia
lead extract for plot/theme text. Cached in data/wiki_cache.json; writes data/wiki_meta.json
for scripts/build_bridge.py.

    python scripts/fetch_wiki.py

Wikidata facts are CC0; Wikipedia extracts are CC BY-SA 4.0. Raw extracts stay in data/
(gitignored); only derived TF-IDF similarity tables are published.
"""
import json
import time
import urllib.parse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "data"
CACHE = ROOT / "data" / "wiki_cache.json"
OUT = ROOT / "data" / "wiki_meta.json"
UA = "movie-tv-recommender/1.0 (https://github.com/KennedyJohnson/movie-tv-recommender)"
WDQS = "https://query.wikidata.org/sparql"
WIKI_API = "https://en.wikipedia.org/w/api.php"
IMDB_BATCH = 250
WIKI_BATCH = 20
PROPS = {"genres": "P136", "cast": "P161", "crew": "P57|P170|P58",
         "countries": "P495", "languages": "P364", "networks": "P449"}
MAX_PEOPLE = 30


def sparql(query):
    headers = {"User-Agent": UA, "Accept": "application/sparql-results+json"}
    for attempt in range(5):
        try:
            r = requests.post(WDQS, data={"query": query, "format": "json"},
                              headers=headers, timeout=120)
        except requests.RequestException:
            time.sleep(2 + attempt * 2)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["results"]["bindings"]
    raise RuntimeError("Wikidata Query Service failed after retries")


def wiki_extracts(titles):
    params = {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
              "redirects": 1, "exlimit": "max", "format": "json", "formatversion": 2,
              "titles": "|".join(titles)}
    for attempt in range(5):
        try:
            r = requests.get(WIKI_API, params=params, headers={"User-Agent": UA}, timeout=60)
        except requests.RequestException:
            time.sleep(2 + attempt * 2)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json()
        break
    else:
        raise RuntimeError("Wikipedia API failed after retries")
    query = data.get("query", {})
    alias = {}
    for mapping in query.get("normalized", []) + query.get("redirects", []):
        alias[mapping["from"]] = mapping["to"]

    def resolve(title):
        seen = set()
        while title in alias and title not in seen:
            seen.add(title)
            title = alias[title]
        return title

    extracts = {p["title"]: p.get("extract", "") for p in query.get("pages", [])}
    return {t: extracts.get(resolve(t), "") for t in titles}


def ids_query(imdbs):
    values = " ".join(f'"{x}"' for x in imdbs)
    return f'''SELECT ?imdb ?item ?article WHERE {{
  VALUES ?imdb {{ {values} }}
  ?item wdt:P345 ?imdb .
  OPTIONAL {{ ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }}
}}'''


def props_query(imdbs):
    values = " ".join(f'"{x}"' for x in imdbs)
    parts = []
    for name, prop in PROPS.items():
        path = prop.replace("|", "|wdt:")
        parts.append(f'{{ ?item wdt:{path} ?val . BIND("{name}" AS ?prop) }}')
    return f'''SELECT ?imdb ?prop ?val WHERE {{
  VALUES ?imdb {{ {values} }}
  ?item wdt:P345 ?imdb .
  ''' + " UNION ".join(parts) + "\n}"


def main():
    movies = json.loads((SITE / "movies.json").read_text(encoding="utf-8"))
    shows = json.loads((SITE / "tv.json").read_text(encoding="utf-8"))
    items = ([("movie", m["id"], m.get("imdb")) for m in movies]
             + [("tv", s["id"], s.get("imdb")) for s in shows])
    imdbs = list(dict.fromkeys(imdb for _, _, imdb in items if imdb))
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    # Normalize older cache entries that used singular field names.
    for entry in cache.values():
        for old, new in (("genre", "genres"), ("country", "countries"),
                         ("language", "languages"), ("network", "networks")):
            if old in entry and new not in entry:
                entry[new] = entry.pop(old)
    missing = [imdb for imdb in imdbs if imdb not in cache]
    print(f"{len(imdbs):,} IMDb ids; {len(missing):,} not cached")

    for start in range(0, len(missing), IMDB_BATCH):
        batch = missing[start:start + IMDB_BATCH]
        found = {}
        for row in sparql(ids_query(batch)):
            imdb = row["imdb"]["value"]
            qid = row["item"]["value"].rsplit("/", 1)[1]
            article = None
            if "article" in row:
                slug = row["article"]["value"].rsplit("/", 1)[1]
                article = urllib.parse.unquote(slug).replace("_", " ")
            if imdb not in found or (article and not found[imdb]["article"]):
                found[imdb] = {"qid": qid, "article": article}
        for imdb in batch:
            cache.setdefault(imdb, {"qid": None, "article": None})
            if imdb in found:
                cache[imdb].update(found[imdb])

        matched = [imdb for imdb in batch if cache[imdb].get("qid")]
        if matched:
            parsed = {}
            for row in sparql(props_query(matched)):
                imdb = row["imdb"]["value"]
                val = row["val"]["value"].rsplit("/", 1)[1]
                parsed.setdefault(imdb, {}).setdefault(row["prop"]["value"], []).append(val)
            for imdb in matched:
                entry = cache[imdb]
                values = parsed.get(imdb, {})
                for name in PROPS:
                    vals = list(dict.fromkeys(values.get(name, [])))
                    if name in ("cast", "crew"):
                        vals = vals[:MAX_PEOPLE]
                    entry[name] = vals
        CACHE.write_text(json.dumps(cache, separators=(",", ":")))
        print(f"  wikidata {min(start + IMDB_BATCH, len(missing)):,}/{len(missing):,}")

    # Wikipedia lead extracts for entries that have an article and haven't been fetched yet.
    todo = [imdb for imdb in imdbs if cache.get(imdb, {}).get("article")
            and not cache[imdb].get("wiki_done")]
    print(f"Fetching Wikipedia extracts for {len(todo):,} articles")
    for start in range(0, len(todo), WIKI_BATCH):
        batch = todo[start:start + WIKI_BATCH]
        titles = [cache[imdb]["article"] for imdb in batch]
        extracts = wiki_extracts(titles)
        for imdb, title in zip(batch, titles):
            cache[imdb]["summary"] = extracts.get(title, "")
            cache[imdb]["wiki_done"] = True
        CACHE.write_text(json.dumps(cache, separators=(",", ":")))
        if (start // WIKI_BATCH) % 25 == 0:
            print(f"  wikipedia {min(start + WIKI_BATCH, len(todo)):,}/{len(todo):,}")

    meta = {"movie": {}, "tv": {}}
    counts = {"movie": 0, "tv": 0}
    defaults = {"qid": None, "article": None, "genres": [], "cast": [], "crew": [],
                "countries": [], "languages": [], "networks": [], "summary": ""}
    for kind, item_id, imdb in items:
        entry = cache.get(imdb) if imdb else None
        if not entry or not entry.get("qid"):
            continue
        meta[kind][str(item_id)] = {k: entry.get(k, v) for k, v in defaults.items()}
        counts[kind] += 1
    OUT.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT}: {counts['movie']:,}/{len(movies):,} movies, {counts['tv']:,}/{len(shows):,} shows")


if __name__ == "__main__":
    main()
