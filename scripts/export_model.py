"""Train the deployed model on all ratings and export small artifacts for the static exporter.

Only movies with at least `min_ratings` ratings are exported, which keeps the artifacts
a few MB and keeps obscure titles with noisy factors out of recommendations.

    python scripts/export_model.py [svdf|pmf|als] [dataset] [min_ratings]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recsys import data, metrics, validate
from recsys.models import EASE, PMF, FunkSVD, ImplicitALS
from scripts.evaluate import MODELS

OUT = Path(__file__).resolve().parents[1] / "artifacts"
POSTERS = data.DATA / "posters.json"  # from scripts/fetch_posters.py
KINDS = {"svdf": (FunkSVD, "SVDF (Funk SVD)"), "pmf": (PMF, "PMF"), "als": (ImplicitALS, "Implicit ALS (tuned)"),
         "ease": (EASE, "EASE")}
EASE_TOPK = 200  # weights kept per movie: the shards are ~19 MB instead of 576 MB
POP_BETAS = (0.0, 0.1, 0.175, 0.25)  # popularity debias: trades a little nDCG for wider coverage


def pick_serving(params, r):
    """Choose how the site's weights are trimmed by measuring on held-out ratings: refit on
    90%, then rank the 10% under each pruning shape and popularity debias. Which one wins
    depends on how sparse the ratings are, so it is measured here instead of set by hand.
    The widest coverage within 1% nDCG of the best keeps the long tail from collapsing."""
    fit_set, hold = data.split(r, test_frac=0.1, seed=11)
    model = EASE(**params).fit(fit_set.users, fit_set.items, fit_set.ratings,
                               r.n_users, r.n_items, verbose=False)
    rows = []
    for axis, axis_name in ((1, "rows"), (0, "columns")):
        for beta in POP_BETAS:
            model.prune(EASE_TOPK, axis, beta)
            res = metrics.ranking(model, fit_set, hold, n_users=5_000)
            rows.append((res["ndcg@10"], res["catalog_coverage"], axis, beta))
            print(f"    prune by {axis_name:8s} pop_beta={beta:<6} nDCG@10 {res['ndcg@10']:.4f}  "
                  f"coverage {res['catalog_coverage']:.3f}")
    best_ndcg = max(row[0] for row in rows)
    # widest coverage among the settings within 1% of the best nDCG (not a tuple sort:
    # that would just pick the highest axis/pop_beta, and collapse the long tail)
    ndcg, coverage, axis, beta = max(
        (row for row in rows if row[0] >= 0.99 * best_ndcg),
        key=lambda row: (row[1], row[0]))
    print(f"  served weights: prune by {'rows' if axis else 'columns'}, pop_beta {beta} "
          f"(nDCG@10 {ndcg:.4f} at {coverage:.3f} coverage)")
    return axis, beta


def readable_title(title):
    """MovieLens files articles at the end ("Matrix, The" -> "The Matrix") and appends
    alternate titles in parentheses, which we drop for display."""
    title = re.sub(r"\s*\((a\.k\.a\. )?[^()]*\)$", "", title) or title
    return re.sub(r"^(.*?), (The|A|An)( \(.*\))?$", r"\2 \1\3", title)


def main(kind="svdf", name="ml-latest", min_ratings="100"):
    cls, label = KINDS[kind]
    r = data.load(name)
    params = MODELS[label][1]
    serving = None
    if kind == "ease":
        print(f"Choosing the served weights on 10% of {name} held out")
        serving = pick_serving(params, r)
    print(f"Training {label} on {len(r.ratings):,} ratings")
    model = cls(**params).fit(r.users, r.items, r.ratings, r.n_users, r.n_items)
    if serving:
        model.prune(EASE_TOPK, *serving)

    counts = np.bincount(r.items, minlength=r.n_items)
    means = np.bincount(r.items, weights=r.ratings, minlength=r.n_items) / counts
    posters = json.loads(POSTERS.read_text())
    meta = data.movies(name).set_index("movieId")
    tmdb_ids = meta["tmdbId"].reindex(r.movie_ids).to_numpy()
    has_poster = np.array([not np.isnan(t) and posters.get(str(int(t))) is not None for t in tmdb_ids])
    # every movie the site shows needs a cover, so drop the few TMDB has no poster for
    keep = np.flatnonzero((counts >= int(min_ratings)) & has_poster)
    keep = keep[np.argsort(-counts[keep])]  # most-rated first, so row 0.. is the onboarding list
    print(f"{(counts >= int(min_ratings)).sum() - len(keep)} movies dropped for missing posters")

    OUT.mkdir(parents=True, exist_ok=True)
    extra = {}
    if kind == "ease":
        # re-index the pruned weights from EASE's own item columns onto the exported movies
        pos = np.full(r.n_items, -1)
        pos[keep] = np.arange(len(keep))
        B = model.B.tocoo()
        rows, cols = pos[model.cols[B.row]], pos[model.cols[B.col]]
        m = (rows >= 0) & (cols >= 0)
        order = np.lexsort((cols[m], rows[m]))
        rows, cols, vals = rows[m][order], cols[m][order], B.data[m][order]
        extra = dict(B_data=vals.astype(np.float32), B_indices=cols.astype(np.int32),
                     B_indptr=np.searchsorted(rows, np.arange(len(keep) + 1)).astype(np.int64))

    np.savez_compressed(
        OUT / "model.npz",
        kind=kind,
        topk=np.int32(EASE_TOPK if serving else 0),
        pop_beta=np.float32(serving[1] if serving else 0.0),
        prune_axis=np.int32(serving[0] if serving else 0),
        **extra,
        Q=(model.Q[keep] if hasattr(model, "Q") else np.zeros((len(keep), 0))).astype(np.float32),
        bi=(model.bi[keep] if hasattr(model, "bi") else np.zeros(len(keep))).astype(np.float32),
        mu=np.float32(getattr(model, "mu", 0.0)),
        reg=np.float32(params.get("reg", 0.1)),
        alpha=np.float32(params.get("alpha", 0.0)),
        min_rating=np.float32(params.get("min_rating") or 3.5),
        graded=bool(params.get("graded", False)),
    )

    movies = []
    for idx in keep:
        mid = int(r.movie_ids[idx])
        row = meta.loc[mid]
        match = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", row["title"])
        tmdb = int(row["tmdbId"])
        movies.append({
            "id": mid,
            "title": readable_title(match.group(1) if match else row["title"]),
            "year": int(match.group(2)) if match else None,
            "genres": [] if row["genres"] == "(no genres listed)" else row["genres"].split("|"),
            "tmdb": tmdb,
            "imdb": None if pd.isna(row["imdbId"]) else f"tt{int(row['imdbId']):07d}",
            "poster": posters[str(tmdb)],
            "n": int(counts[idx]),
            "avg": round(float(means[idx]), 2),
        })
    (OUT / "movies.json").write_text(json.dumps(movies, ensure_ascii=False), encoding="utf-8")
    if kind == "ease":  # only the EASE export carries the weight rows the static site uses
        print(validate.check_artifacts(OUT))
    print(f"Exported {len(movies):,} movies to {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
