"""Link movies and TV shows by content, so ratings on one side can recommend the other.

No dataset has the same people rating both movies and TV here (MovieLens is movies only),
so the movie<->TV links come from TMDB metadata instead of ratings: genres, keywords,
cast, directors/writers/creators, original language, decade and plot-summary words.
Each group is TF-IDF weighted, and items are compared by cosine similarity.

    TMDB_API_KEY=... python scripts/build_bridge.py

Reads docs/data/movies.json, docs/data/tv.json and data/tv_meta.json (from fetch_tv.py);
caches movie metadata in data/movie_meta.json. Writes docs/data/bridge.bin:
  int32  header: version, n_movies, n_tv, K, movie checksum, tv checksum
  uint16 movie->TV indices [n_movies*K], then TV->movie indices [n_tv*K]  (65535 = none)
  uint8  similarities for the same slots, scaled 0..255
The checksums let the browser ignore a bridge built for a different catalog.
"""
import json
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "data"
MOVIE_META = ROOT / "data" / "movie_meta.json"
TV_META = ROOT / "data" / "tv_meta.json"
OUT = SITE / "bridge.bin"
API = "https://api.themoviedb.org/3"
K = 20            # cross-type neighbours kept per title
MIN_SIM = 0.05    # weaker links are noise
POP_GAMMA = 4     # neighbours are chosen by sim * popularity percentile^4 (matches docs/hybrid.js)
NONE = 65535
# how much each kind of evidence counts; keywords and people carry the most
GROUP_WEIGHTS = {"genre": 0.6, "keyword": 1.0, "person": 0.8, "text": 0.5, "lang": 0.3, "decade": 0.2}
# plot words in more than 10% of summaries say nothing; every other group keeps all its tokens
MAX_DF = {"text": 0.1}
WRITER_JOBS = {"Director", "Screenplay", "Writer", "Story", "Novel", "Characters", "Creator", "Author"}
GENRE_TOKENS = {"Science Fiction": ["Sci-Fi"], "Sci-Fi & Fantasy": ["Sci-Fi", "Fantasy"],
                "Action & Adventure": ["Action", "Adventure"], "War & Politics": ["War"],
                "Kids": ["Family"], "TV Movie": []}
STOP = set("""a about after again against all also an and another any are around as at away back be
because been before being between both but by can come could did do does down during each even ever
every find finds first for from get gets go goes had has have he her here him his how however if in
into is it its just know life like live lives make makes man many may more most much must new no not
now of off on once one only or other our out over own people find set she should so some soon still
such take takes than that the their them then there these they thing this those through time to
together too two under until up upon us very was way we were what when where which while who whose
why will with world would year years yet you young your""".split())


def checksum(ids):
    s = 0
    for i, x in enumerate(ids):
        s = (s + x * (i + 1)) % 2147483647
    return s


def fetch_movie_meta(movies):
    cache = {int(k): v for k, v in json.loads(MOVIE_META.read_text()).items()} if MOVIE_META.exists() else {}
    todo = [m["tmdb"] for m in movies if m["tmdb"] not in cache]
    print(f"{len(todo):,} movie details to fetch ({len(cache):,} cached)")
    if todo:
        key = os.environ["TMDB_API_KEY"]
        session = requests.Session()

        def get(tmdb_id):
            for attempt in range(5):
                resp = session.get(f"{API}/movie/{tmdb_id}", timeout=30,
                                   params={"api_key": key, "append_to_response": "keywords,credits"})
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                if not resp.ok:
                    return tmdb_id, None
                d = resp.json()
                return tmdb_id, {
                    "genres": [g["name"] for g in d.get("genres", [])],
                    "keywords": [k["id"] for k in (d.get("keywords") or {}).get("keywords", [])],
                    "cast": [c["id"] for c in (d.get("credits") or {}).get("cast", [])[:8]],
                    "crew": [c["id"] for c in (d.get("credits") or {}).get("crew", []) if c.get("job") in WRITER_JOBS],
                    "overview": d.get("overview") or "",
                    "language": d.get("original_language"),
                }
            return tmdb_id, None

        with ThreadPoolExecutor(16) as pool:
            for n, (tmdb_id, meta) in enumerate(pool.map(get, todo), 1):
                if meta is not None:
                    cache[tmdb_id] = meta
                if n % 2000 == 0:
                    print(f"  {n:,}/{len(todo):,}")
                    MOVIE_META.write_text(json.dumps(cache))
        MOVIE_META.parent.mkdir(exist_ok=True)
        MOVIE_META.write_text(json.dumps(cache))
    return cache


def tokens(meta, year):
    """Content tokens for one title, grouped by kind of evidence."""
    words = [w for w in re.findall(r"[a-z]{3,}", (meta.get("overview") or "").lower()) if w not in STOP]
    return {
        "genre": [t for g in meta.get("genres", []) for t in GENRE_TOKENS.get(g, [g])],
        "keyword": [f"k{k}" for k in meta.get("keywords", [])],
        "person": [f"p{p}" for p in meta.get("cast", []) + meta.get("crew", [])],
        "text": words,
        "lang": [meta["language"]] if meta.get("language") else [],
        "decade": [str(year // 10 * 10)] if year else [],
    }


def l2_normalize(X):
    """Scale each row to unit length (all-zero rows stay zero)."""
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1
    return sparse.diags(1 / norms) @ X


def tfidf(docs, n_rows, max_df=1.0):
    """Rows of token lists -> L2-normalized TF-IDF matrix. Tokens seen once can't link two titles."""
    df = Counter(t for doc in docs for t in set(doc))
    vocab = {t: j for j, t in enumerate(t for t, c in df.items() if 2 <= c <= max_df * n_rows)}
    rows, cols, vals = [], [], []
    for i, doc in enumerate(docs):
        for t, c in Counter(doc).items():
            if t in vocab:
                rows.append(i)
                cols.append(vocab[t])
                vals.append((1 + math.log(c)) * (math.log((n_rows + 1) / (df[t] + 1)) + 1))
    return l2_normalize(sparse.csr_matrix((vals, (rows, cols)), shape=(n_rows, max(len(vocab), 1)), dtype=np.float32))


def features(metas, years):
    groups = [tokens(m, y) for m, y in zip(metas, years)]
    n = len(groups)
    return l2_normalize(sparse.hstack([w * tfidf([g[name] for g in groups], n, MAX_DF.get(name, 1.0))
                                       for name, w in GROUP_WEIGHTS.items()]).tocsr())


def top_k(S):
    """Top-K columns per row of a dense similarity matrix, as (indices, quantized raw sims).
    Columns are ranked by sim x popularity, the same weighting the browser applies, so the
    K slots go to titles that can actually rank. Columns are in catalog (most-popular-first) order."""
    k = min(K, S.shape[1])
    weighted = S * ((1 - np.arange(S.shape[1]) / S.shape[1]) ** POP_GAMMA)[None, :]
    idx = np.argpartition(-weighted, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(weighted, idx, axis=1), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    sims = np.take_along_axis(S, idx, axis=1)
    out_idx = np.full((S.shape[0], K), NONE, dtype=np.uint16)
    out_sim = np.zeros((S.shape[0], K), dtype=np.uint8)
    keep = sims >= MIN_SIM
    out_idx[:, :k] = np.where(keep, idx, NONE)
    out_sim[:, :k] = np.where(keep, np.round(np.clip(sims, 0, 1) * 255), 0)
    return out_idx, out_sim


def main():
    movies = json.loads((SITE / "movies.json").read_text(encoding="utf-8"))
    shows = json.loads((SITE / "tv.json").read_text(encoding="utf-8"))
    tv_meta = {m["id"]: m for m in json.loads(TV_META.read_text(encoding="utf-8"))}
    movie_meta = fetch_movie_meta(movies)

    # one shared vocabulary, so a keyword or actor means the same column on both sides
    metas = [movie_meta.get(m["tmdb"], {}) for m in movies] + [tv_meta.get(s["id"], {}) for s in shows]
    years = [m["year"] for m in movies] + [s["year"] for s in shows]
    X = features(metas, years)
    Xm, Xt = X[:len(movies)], X[len(movies):]

    S = (Xm @ Xt.T).toarray().astype(np.float32)  # movies x shows
    m2t_idx, m2t_sim = top_k(S)
    t2m_idx, t2m_sim = top_k(S.T.copy())

    # sanity check: content similarity should rediscover some of TMDB's own TV recommendations
    T = (Xt @ Xt.T).toarray()
    np.fill_diagonal(T, -1)
    content_top = np.argsort(-T, axis=1)[:, :K]
    hits = [len(set(content_top[i]) & set(s["recs"][:K])) / min(K, len(s["recs"]))
            for i, s in enumerate(shows) if s["recs"]]
    print(f"TV sanity check: content top-{K} contains {np.mean(hits):.1%} of TMDB's top-{K} recommendations")

    header = np.array([1, len(movies), len(shows), K, checksum(m["id"] for m in movies),
                       checksum(s["id"] for s in shows)], dtype=np.int32)
    with OUT.open("wb") as f:
        for arr in (header, m2t_idx, t2m_idx, m2t_sim, t2m_sim):
            f.write(arr.tobytes())
    linked = (m2t_idx[:, 0] != NONE).mean()
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB); {linked:.0%} of movies link to at least one show")


if __name__ == "__main__":
    main()
