"""Convert artifacts/ (EASE) into static files so the site runs on GitHub Pages with no server.

EASE scores = sum of the liked movies' weight rows, so the browser only needs the rows for the
movies a visitor rated. Rows are split into shards of SHARD rows; each shard is one small binary:
  int32 [nrows, nnz], int32 indptr[nrows+1], int32 indices[nnz], float32 data[nnz]

Writes docs/data.new/ and swaps it into docs/data/ only after recsys.validate.check_static passes, so
a failed export leaves the last published model serving.

    python scripts/export_static.py
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recsys import validate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART, OUT = ROOT / "artifacts", ROOT / "docs" / "data"
STAGE = OUT.with_name("data.new")
SHARD = 100

m = np.load(ART / "model.npz")
if str(m["kind"]) != "ease":
    raise SystemExit("static export supports the EASE model only (export with: python scripts/export_model.py ease)")
indptr, indices, data = m["B_indptr"], m["B_indices"], m["B_data"]
movies = json.loads((ART / "movies.json").read_text(encoding="utf-8"))

shutil.rmtree(STAGE, ignore_errors=True)
(STAGE / "ease").mkdir(parents=True)
for s, start in enumerate(range(0, len(movies), SHARD)):
    end = min(start + SHARD, len(movies))
    lo, hi = indptr[start], indptr[end]
    with open(STAGE / "ease" / f"{s}.bin", "wb") as f:
        np.array([end - start, hi - lo], np.int32).tofile(f)
        (indptr[start:end + 1] - lo).astype(np.int32).tofile(f)
        indices[lo:hi].astype(np.int32).tofile(f)
        data[lo:hi].astype(np.float32).tofile(f)

(STAGE / "movies.json").write_text(json.dumps(movies, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
(STAGE / "meta.json").write_text(json.dumps({"shard": SHARD, "min_rating": float(m["min_rating"]),
                                             "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}))
# Written by the workflow after this step; keep the published copies so the staged export validates.
for name in ("last_updated.json", "source_modified.txt"):
    if (OUT / name).exists():
        shutil.copy(OUT / name, STAGE / name)
print(validate.check_static(STAGE))
print("published", len(validate.publish(STAGE, OUT)), "entries to docs/data")
print(f"{len(movies)} movies, {s + 1} shards -> {OUT}")
