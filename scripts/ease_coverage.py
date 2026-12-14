"""Sweep EASE's served weights -- how they are pruned and how much popularity debias -- and
report nDCG@10 against catalog coverage on the test split.

    python scripts/ease_coverage.py [dataset]

Writes results/ease_coverage.{json,md}. One EASE fit, then every setting in
scripts/export_model.py's grid (EASE_TOPK, POP_BETAS) is ranked, so the served model is
compared on the same data the benchmark runs on.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recsys import data, metrics
from recsys.models import EASE

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOPKS = [None, 200]
AXES = [("columns", 0), ("rows", 1)]
BETAS = [0.0, 0.1, 0.175, 0.25]


def main(name="ml-latest"):
    r = data.load(name)
    train, test = data.split(r)
    t0 = time.time()
    model = EASE(reg=1000.0, min_rating=3.5).fit(
        train.users, train.items, train.ratings, r.n_users, r.n_items, verbose=False)
    print(f"fit {time.time() - t0:.1f}s")

    rows = []
    for topk in TOPKS:
        # without pruning the axis and pop_beta sweep collapse onto a single model
        for axis_name, axis in (AXES if topk else [("-", 1)]):
            for beta in (BETAS if topk else [0.0]):
                model.prune(topk, axis, beta)
                res = metrics.ranking(model, train, test)
                row = {"topk": topk or "none", "prune_by": axis_name, "pop_beta": beta,
                       "ndcg@10": round(res["ndcg@10"], 4), "coverage": round(res["catalog_coverage"], 4),
                       "precision@10": round(res["precision@10"], 4), "recall@10": round(res["recall@10"], 4)}
                rows.append(row)
                print(row, flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "ease_coverage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["| EASE pruning | prune by | pop_beta | nDCG@10 | Catalog coverage | Precision@10 | Recall@10 |",
             "|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['topk']} | {x['prune_by']} | {x['pop_beta']} | {x['ndcg@10']:.4f} | "
                     f"{x['coverage']:.4f} | {x['precision@10']:.4f} | {x['recall@10']:.4f} |")
    (RESULTS / "ease_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
