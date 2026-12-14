"""Build TV show similarity and movie<->TV links by content.

MovieLens has no TV ratings, so TV-to-TV picks and movie<->TV links come from content
similarity over metadata that is allowed to be reused:
  - movie side: MovieLens genres, year and title words (docs/data/movies.json)
  - TV side: TVmaze genres, summary, title, language, network, type and year
    (docs/data/tv.json + data/tv_meta.json from scripts/fetch_tv.py)
Each group is TF-IDF weighted and compared by cosine similarity.

    python scripts/build_bridge.py

Writes docs/data/tv_similar.bin and docs/data/bridge.bin. TV-derived data is shared under
CC BY-SA 4.0, matching TVmaze's license.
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
K = 20            # neighbours kept per title
MIN_SIM = 0.05    # weaker links are noise
POP_GAMMA = 4     # neighbours are chosen by sim * popularity percentile^4 (matches docs/hybrid.js)
NONE = 65535
# How much each kind of evidence counts. Genres and plot/title words carry the most; fields
# only TV shows have (language, network, type) shape TV-to-TV picks but don't cross over.
GROUP_WEIGHTS = {"genre": 0.8, "text": 0.5, "decade": 0.2, "lang": 0.3, "network": 0.3, "type": 0.1}
MAX_DF = {"text": 0.1}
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


def words(text):
    return [w for w in re.findall(r"[a-z]{3,}", (text or "").lower()) if w not in STOP]


def tokens(meta, year, title=""):
    """Content tokens for one title, grouped by kind of evidence."""
    return {
        "genre": list(meta.get("genres", [])),
        "text": words(title) + words(meta.get("summary") or meta.get("overview") or ""),
        "decade": [f"d{(year // 10) * 10}"] if year else [],
        "lang": [meta["language"]] if meta.get("language") else [],
        "network": [meta["network"]] if meta.get("network") else [],
        "type": [meta["type"]] if meta.get("type") else [],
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


def features(metas, years, titles):
    groups = [tokens(m, y, t) for m, y, t in zip(metas, years, titles)]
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

    # One shared vocabulary, so a genre or word means the same column on both sides.
    movie_meta = [{"genres": m.get("genres", [])} for m in movies]
    show_meta = [tv_meta.get(s["id"], {}) for s in shows]
    years = [m.get("year") for m in movies] + [s.get("year") for s in shows]
    titles = [m["title"] for m in movies] + [s["title"] for s in shows]
    X = features(movie_meta + show_meta, years, titles)
    Xm, Xt = X[:len(movies)], X[len(movies):]

    # TV -> TV content similarity.
    T = (Xt @ Xt.T).toarray().astype(np.float32)
    np.fill_diagonal(T, 0)
    t_idx, t_sim = top_k(T)
    tv_header = np.array([1, len(shows), K, checksum(s["id"] for s in shows)], dtype=np.int32)
    tv_buf = tv_header.tobytes() + t_idx.tobytes() + t_sim.tobytes()
    atomic_write(SITE / "tv_similar.bin", tv_buf)

    # Movie <-> TV content bridge.
    S = (Xm @ Xt.T).toarray().astype(np.float32)
    m2t_idx, m2t_sim = top_k(S)
    t2m_idx, t2m_sim = top_k(S.T.copy())
    header = np.array([1, len(movies), len(shows), K, checksum(m["id"] for m in movies),
                       checksum(s["id"] for s in shows)], dtype=np.int32)
    bridge_buf = (header.tobytes() + m2t_idx.tobytes() + t2m_idx.tobytes()
                  + m2t_sim.tobytes() + t2m_sim.tobytes())
    atomic_write(SITE / "bridge.bin", bridge_buf)

    linked_m = (m2t_idx[:, 0] != NONE).mean()
    linked_t = (t2m_idx[:, 0] != NONE).mean()
    print(f"Wrote {SITE / 'tv_similar.bin'} ({(SITE / 'tv_similar.bin').stat().st_size / 1e3:.0f} KB): "
          f"{(t_idx[:, 0] != NONE).mean():.0%} of shows have neighbours")
    print(f"Wrote {SITE / 'bridge.bin'} ({(SITE / 'bridge.bin').stat().st_size / 1e6:.2f} MB): "
          f"{linked_m:.0%} of movies and {linked_t:.0%} of shows link across")


if __name__ == "__main__":
    main()
