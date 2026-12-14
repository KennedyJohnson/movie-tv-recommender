"""Build TV show similarity and movie<->TV links by content.

MovieLens has no TV ratings, so TV-to-TV picks and movie<->TV links come from content
similarity over metadata that is allowed to be reused:
  - MovieLens: genres, year, title, and tag-genome words (data/ml-latest/genome-*.parquet)
  - TVmaze: genres, summary, title, language, network, type, year, cast/crew
    (docs/data/tv.json + data/tv_meta.json from scripts/fetch_tv.py)
  - Wikipedia/Wikidata: lead extracts, genres, cast, crew, country, language, broadcaster
    (data/wiki_meta.json from scripts/fetch_wiki.py)
Each group is TF-IDF weighted and compared by cosine similarity.

    python scripts/build_bridge.py

Writes docs/data/tv_similar.bin and docs/data/bridge.bin. TV-derived data is shared under
CC BY-SA 4.0, matching TVmaze and Wikipedia's licenses; Wikidata facts are CC0.
"""
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "data"
TV_META = ROOT / "data" / "tv_meta.json"
WIKI_META = ROOT / "data" / "wiki_meta.json"
GENOME_TAGS = ROOT / "data" / "ml-latest" / "genome-tags.parquet"
GENOME_SCORES = ROOT / "data" / "ml-latest" / "genome-scores.parquet"
K = 20            # neighbours kept per title
MIN_SIM = 0.05    # weaker links are noise
POP_GAMMA = 4     # neighbours are chosen by sim * popularity percentile^4 (matches docs/hybrid.js)
NONE = 65535
# How much each kind of evidence counts. Plot/tag words and people carry the most; fields
# only TV shows have (network, type) shape TV-to-TV picks but don't cross over.
GROUP_WEIGHTS = {"genre": 0.6, "person": 0.8, "text": 1.0, "lang": 0.3, "country": 0.2,
                 "network": 0.3, "decade": 0.2, "type": 0.1}
MAX_DF = {"text": 0.1}
STOP = set("""a about after again against all also an and another any are around as at away back be
because been before being between both but by can come could did do does down during each even ever
every find finds first for from get gets go goes had has have he her here him his how however if in
into is it its just know life like live lives make makes man many may more most much must new no not
now of off on once one only or other our out over own people find set she should so some soon still
such take takes than that the their them then there these they thing this those through time to
together too two under until up upon us very was way we were what when where which while who whose
why will with world would year years yet you young your
imdb oscar oscars emmy emmys bafta golden globe globes festival festivals sundance cannes
masterpiece excellent outstanding brilliant amazing awesome terrible boring predictable cliche cliches
acting actor actors actress director directed movie movies film films show shows series television
episode episodes season seasons character characters story plot script screenplay scene scenes
award awards best great good top""".split())


def checksum(ids):
    s = 0
    for i, x in enumerate(ids):
        s = (s + x * (i + 1)) % 2147483647
    return s


def words(text):
    return [w for w in re.findall(r"[a-z]{3,}", (text or "").lower()) if w not in STOP]


def load_genome(movie_ids):
    """Top MovieLens genome-tag words for each movie in the catalog."""
    if not (GENOME_TAGS.exists() and GENOME_SCORES.exists()):
        print("genome tag files not found; movie text uses titles/Wikipedia only")
        return {}
    import pandas as pd

    tags = pd.read_parquet(GENOME_TAGS).set_index("tagId")["tag"].to_dict()
    scores = pd.read_parquet(GENOME_SCORES)
    scores = scores[scores["movieId"].isin(movie_ids) & (scores["relevance"] >= 0.35)]
    scores = scores.sort_values(["movieId", "relevance"], ascending=[True, False])
    out = {}
    for movie_id, group in scores.groupby("movieId"):
        toks = []
        for tag_id in group.head(20)["tagId"]:
            toks.extend(words(str(tags.get(tag_id, ""))))
        if toks:
            out[int(movie_id)] = toks
    return out


def tokens(entry):
    """Content tokens for one title, grouped by kind of evidence."""
    wiki = entry.get("wiki") or {}
    lang = ([f"tv:{entry['language']}"] if entry.get("language") else []) \
        + [f"wd:{q}" for q in wiki.get("languages", [])]
    network = ([f"tv:{entry['network']}"] if entry.get("network") else []) \
        + [f"wd:{q}" for q in wiki.get("networks", [])]
    return {
        "genre": [f"g:{g}" for g in entry.get("genres", [])]
                 + [f"wg:{q}" for q in wiki.get("genres", [])],
        "person": [f"tv:{p}" for p in entry.get("cast", []) + entry.get("crew", [])]
                  + [f"wd:{q}" for q in wiki.get("cast", []) + wiki.get("crew", [])],
        "text": words(entry.get("title", "")) + words(entry.get("summary", ""))
                + words(wiki.get("summary", "")) + entry.get("tag_words", []),
        "lang": lang,
        "country": [f"wd:{q}" for q in wiki.get("countries", [])],
        "network": network,
        "decade": [f"d{(entry['year'] // 10) * 10}"] if entry.get("year") else [],
        "type": [entry["type"]] if entry.get("type") else [],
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


def features(entries):
    groups = [tokens(e) for e in entries]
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


def atomic_write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main():
    movies = json.loads((SITE / "movies.json").read_text(encoding="utf-8"))
    shows = json.loads((SITE / "tv.json").read_text(encoding="utf-8"))
    tv_meta = {m["id"]: m for m in json.loads(TV_META.read_text(encoding="utf-8"))}
    wiki = json.loads(WIKI_META.read_text(encoding="utf-8")) if WIKI_META.exists() else {"movie": {}, "tv": {}}
    genome = load_genome({int(m["id"]) for m in movies})

    movie_entries = []
    for m in movies:
        entry = dict(m)
        entry["wiki"] = wiki.get("movie", {}).get(str(m["id"]), {})
        entry["tag_words"] = genome.get(int(m["id"]), [])
        movie_entries.append(entry)
    show_entries = []
    for s in shows:
        entry = dict(tv_meta.get(s["id"], {}))
        entry.update({"id": s["id"], "title": s["title"], "year": s.get("year"),
                      "genres": s.get("genres", [])})
        entry["wiki"] = wiki.get("tv", {}).get(str(s["id"]), {})
        show_entries.append(entry)

    X = features(movie_entries + show_entries)
    Xm, Xt = X[:len(movies)], X[len(movies):]

    # TV -> TV content similarity.
    T = (Xt @ Xt.T).toarray().astype(np.float32)
    np.fill_diagonal(T, 0)
    t_idx, t_sim = top_k(T)
    tv_header = np.array([1, len(shows), K, checksum(s["id"] for s in shows)], dtype=np.int32)
    atomic_write(SITE / "tv_similar.bin", tv_header.tobytes() + t_idx.tobytes() + t_sim.tobytes())

    # Movie <-> TV content bridge.
    S = (Xm @ Xt.T).toarray().astype(np.float32)
    m2t_idx, m2t_sim = top_k(S)
    t2m_idx, t2m_sim = top_k(S.T.copy())
    header = np.array([1, len(movies), len(shows), K, checksum(m["id"] for m in movies),
                       checksum(s["id"] for s in shows)], dtype=np.int32)
    atomic_write(SITE / "bridge.bin",
                 header.tobytes() + m2t_idx.tobytes() + t2m_idx.tobytes()
                 + m2t_sim.tobytes() + t2m_sim.tobytes())

    linked_m = (m2t_idx[:, 0] != NONE).mean()
    linked_t = (t2m_idx[:, 0] != NONE).mean()
    print(f"Wrote {SITE / 'tv_similar.bin'} ({(SITE / 'tv_similar.bin').stat().st_size / 1e3:.0f} KB): "
          f"{(t_idx[:, 0] != NONE).mean():.0%} of shows have neighbours")
    print(f"Wrote {SITE / 'bridge.bin'} ({(SITE / 'bridge.bin').stat().st_size / 1e6:.2f} MB): "
          f"{linked_m:.0%} of movies and {linked_t:.0%} of shows link across")
    print(f"features: {len(genome):,}/{len(movies):,} movies with genome tags; "
          f"wiki movie/tv {len(wiki.get('movie', {})):,}/{len(wiki.get('tv', {})):,}")


if __name__ == "__main__":
    main()
