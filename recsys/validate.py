"""Schema checks for the MovieLens parquets, the EASE artifacts, and the exported static site data.

    python scripts/export_static.py   -> builds docs/data.new/, validates it, then swaps in docs/data/
    python -m recsys.validate [docs/data]    # check a committed export (CI runs this; no data needed)

MovieLens and the parquet conversion are not committed, so the input checks run where the data exists
(the monthly refresh); the export checks run anywhere.
"""
import json
import math
import os
import shutil
import struct
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
STATIC = ROOT / "docs" / "data"

RATING_COLUMNS = {"userId", "movieId", "rating"}
MOVIE_COLUMNS = {"movieId", "title", "genres"}
LINK_COLUMNS = {"movieId", "tmdbId", "imdbId"}
MOVIE_KEYS = {"id", "title", "year", "genres", "tmdb", "imdb", "poster", "n", "avg"}
TV_KEYS = {"id", "title", "year", "genres", "tvmaze", "imdb", "poster", "n", "avg"}
META_KEYS = {"shard", "min_rating", "updated"}
ARTIFACT_KEYS = {"kind", "B_data", "B_indices", "B_indptr", "min_rating"}


class SchemaError(RuntimeError):
    """An input or output file is missing a required field, has the wrong shape, or holds implausible values."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def _json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SchemaError(f"{path}: missing") from None
    except json.JSONDecodeError as e:
        raise SchemaError(f"{path}: not valid JSON ({e}); write was truncated") from None


def _finite(v, where: str) -> float:
    require(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
            f"{where}: expected a finite number, got {v!r}")
    return float(v)


def _checksum(ids) -> int:
    s = 0
    for i, x in enumerate(ids):
        s = (s + int(x) * (i + 1)) % 2147483647
    return s


def _iso(s, where: str) -> None:
    try:
        datetime.strptime(str(s)[:10], "%Y-%m-%d")
    except ValueError:
        raise SchemaError(f"{where}: expected an ISO date, got {s!r}") from None


# ---------- inputs ----------
_checked: set[str] = set()


def check_inputs_once(name: str = "ml-latest") -> None:
    """The loaders all read the same three parquets; check them once per process."""
    if name not in _checked:
        check_inputs(name)
        _checked.add(name)


def check_inputs(name: str = "ml-latest", data_dir: Path | None = None) -> str:
    """The converted MovieLens parquets: fields, row counts, rating range."""
    import pyarrow.parquet as pq

    base = Path(data_dir or DATA) / name
    counts = {}
    for fname, need, min_rows in (("ratings", RATING_COLUMNS, 1000), ("movies", MOVIE_COLUMNS, 100),
                                  ("links", LINK_COLUMNS, 100)):
        path = base / f"{fname}.parquet"
        require(path.exists(), f"{path}: missing; run scripts/download_data.py")
        meta = pq.ParquetFile(path)
        cols = set(meta.schema_arrow.names)
        missing = sorted(need - cols)
        require(not missing, f"{path}: missing column(s) {missing}; MovieLens changed its fields")
        require(meta.metadata.num_rows >= min_rows, f"{path}: only {meta.metadata.num_rows} rows")
        counts[fname] = meta.metadata.num_rows
    import pandas as pd

    r = pd.read_parquet(base / "ratings.parquet", columns=["rating"])
    lo, hi = float(r.rating.min()), float(r.rating.max())
    require(lo >= 0.5 and hi <= 5.0, f"{base / 'ratings.parquet'}: rating range {lo}..{hi} is outside 0.5..5")
    m = pd.read_parquet(base / "movies.parquet", columns=["movieId"])
    require(not m.movieId.duplicated().any(), f"{base / 'movies.parquet'}: duplicate movieId")
    return "ok inputs: " + ", ".join(f"{k} {v:,}" for k, v in counts.items())


def check_artifacts(art: Path = ARTIFACTS) -> str:
    """artifacts/model.npz + artifacts/movies.json, as written by export_model.py."""
    art = Path(art)
    model = art / "model.npz"
    require(model.exists(), f"{model}: missing; run scripts/export_model.py ease")
    with np.load(model) as m:
        missing = sorted(ARTIFACT_KEYS - set(m.files))
        require(not missing, f"{model}: missing array(s) {missing}")
        require(str(m["kind"]) == "ease", f"{model}: kind is {str(m['kind'])!r}, the static site needs 'ease'")
        require(0 <= float(m["min_rating"]) <= 5, f"{model}: min_rating {float(m['min_rating'])!r}")
        indptr, indices, data = m["B_indptr"], m["B_indices"], m["B_data"]
        require(len(indptr) >= 2 and indptr[0] == 0, f"{model}: B_indptr is not a CSR pointer array")
        require(indptr[-1] == len(indices) == len(data), f"{model}: B_indptr ends at {indptr[-1]} but there are "
                f"{len(indices)} indices / {len(data)} values")
        require(bool(np.isfinite(data).all()), f"{model}: non-finite weights")
        require(indices.min() >= 0, f"{model}: negative column index")
    movies_path = art / "movies.json"
    movies = _json(movies_path)
    require(isinstance(movies, list) and movies, f"{movies_path}: no movies")
    require(int(indices.max()) < len(movies), f"{model}: column index {int(indices.max())} is past the "
            f"{len(movies)} movies in movies.json")
    return f"ok artifacts: {len(movies):,} movies, {len(data):,} weights"


# ---------- static export ----------
def check_static(out: Path = STATIC) -> str:
    """Everything docs/recommender.js and docs/app.js read."""
    out = Path(out)
    require(out.is_dir(), f"{out}: export directory is missing")
    meta = _json(out / "meta.json")
    missing = sorted(META_KEYS - set(meta))
    require(not missing, f"{out / 'meta.json'}: missing key(s) {missing}")
    shard = meta["shard"]
    require(isinstance(shard, int) and shard > 0, f"{out / 'meta.json'}: shard {shard!r} is not a positive integer")
    require(0 <= _finite(meta["min_rating"], f"{out / 'meta.json'}: min_rating") <= 5,
            f"{out / 'meta.json'}: min_rating is outside 0..5")
    _iso(meta["updated"], f"{out / 'meta.json'}: updated")

    movies = _json(out / "movies.json")
    require(isinstance(movies, list) and movies, f"{out / 'movies.json'}: no movies")
    ids = set()
    for i, m in enumerate(movies):
        where = f"{out / 'movies.json'}: entry {i}"
        miss = sorted(MOVIE_KEYS - set(m))
        require(not miss, f"{where} is missing {miss}")
        require(isinstance(m["id"], int) and m["id"] > 0, f"{where}: id {m['id']!r}")
        require(m["id"] not in ids, f"{where}: duplicate id {m['id']}")
        ids.add(m["id"])
        require(isinstance(m["title"], str) and m["title"].strip(), f"{where}: empty title")
        require(m["year"] is None or (1800 <= int(m["year"]) <= datetime.now().year + 2),
                f"{where}: year {m['year']!r} is implausible")
        require(isinstance(m["genres"], list), f"{where}: genres is not a list")
        require(isinstance(m["poster"], str) and m["poster"], f"{where}: no poster")
        require(_finite(m["n"], f"{where}: n") > 0, f"{where}: no ratings")
        require(0.5 <= _finite(m["avg"], f"{where}: avg") <= 5, f"{where}: average rating {m['avg']!r}")

    n_shards = (len(movies) + shard - 1) // shard
    files = sorted((out / "ease").glob("*.bin"), key=lambda p: int(p.stem))
    require([int(p.stem) for p in files] == list(range(n_shards)),
            f"{out / 'ease'}: expected shards 0..{n_shards - 1}, found {[p.stem for p in files][:8]}")
    for s, p in enumerate(files):
        start = s * shard
        rows = min(shard, len(movies) - start)
        where = str(p)
        buf = p.read_bytes()
        require(len(buf) >= 8, f"{where}: file is {len(buf)} bytes, too short for a header")
        nrows, nnz = struct.unpack("<2i", buf[:8])
        require(nrows == rows, f"{where}: {nrows} rows, expected {rows} (movies.json and shard disagree)")
        require(0 <= nnz <= rows * len(movies), f"{where}: nnz {nnz} is implausible")
        require(len(buf) == 8 + 4 * (nrows + 1) + 8 * nnz,
                f"{where}: file size {len(buf)} does not match {nrows} rows and {nnz} weights; write was truncated")
        indptr = np.frombuffer(buf, dtype="<i4", count=nrows + 1, offset=8)
        indices = np.frombuffer(buf, dtype="<i4", count=nnz, offset=8 + 4 * (nrows + 1))
        data = np.frombuffer(buf, dtype="<f4", count=nnz, offset=8 + 4 * (nrows + 1 + nnz))
        require(indptr[0] == 0 and indptr[-1] == nnz and bool((np.diff(indptr) >= 0).all()),
                f"{where}: row pointers are not monotone")
        if nnz:
            require(int(indices.min()) >= 0 and int(indices.max()) < len(movies),
                    f"{where}: column index outside the {len(movies)}-movie catalog")
            for r in range(nrows):
                row = indices[indptr[r]:indptr[r + 1]]
                require(bool((np.diff(row) >= 0).all()), f"{where}: row {r} indices are not sorted; an old export format")
            require(bool(np.isfinite(data).all()), f"{where}: non-finite weights")

    stamp = out / "last_updated.json"
    if stamp.exists():
        body = _json(stamp)
        require(set(body) >= {"updated", "retrained"}, f"{stamp}: expected updated/retrained")
        _iso(body["updated"], f"{stamp}: updated")
    # Written by the workflow for its change check, not by the exporter; absent on a first run.
    marker = out / "source_modified.txt"
    if marker.exists():
        require(marker.read_text().strip(), f"{marker}: empty")
    tv = _check_tv(out, movies)
    if tv:
        return f"ok: {len(movies):,} movies in {n_shards} shards; {tv}"
    return f"ok: {len(movies):,} movies in {n_shards} shards"


def _check_tv(out: Path, movies: list) -> str:
    """Optional TV catalog and the content-similarity/bridge binaries built from it."""
    tv_path, sim_path, bridge_path = out / "tv.json", out / "tv_similar.bin", out / "bridge.bin"
    if not tv_path.exists():
        require(not sim_path.exists() and not bridge_path.exists(),
                f"{out}: TV similarity/bridge files exist without tv.json")
        return ""
    shows = _json(tv_path)
    require(isinstance(shows, list) and shows, f"{tv_path}: no shows")
    ids = set()
    for i, show in enumerate(shows):
        where = f"{tv_path}: entry {i}"
        miss = sorted(TV_KEYS - set(show))
        require(not miss, f"{where} is missing {miss}")
        require(isinstance(show["id"], int) and show["id"] > 0, f"{where}: id {show['id']!r}")
        require(show["id"] not in ids, f"{where}: duplicate id {show['id']}")
        ids.add(show["id"])
        require(isinstance(show["title"], str) and show["title"].strip(), f"{where}: empty title")
        require(show["year"] is None or (1900 <= int(show["year"]) <= datetime.now().year + 2),
                f"{where}: year {show['year']!r} is implausible")
        require(isinstance(show["genres"], list), f"{where}: genres is not a list")
        require(isinstance(show["poster"], str) and show["poster"].startswith("https://"),
                f"{where}: poster is not an https URL")
        require(_finite(show["n"], f"{where}: n") > 0, f"{where}: no popularity weight")
        require(0.5 <= _finite(show["avg"], f"{where}: avg") <= 5, f"{where}: average rating {show['avg']!r}")

    n_tv = len(shows)
    sum_tv = _checksum(show["id"] for show in shows)

    if sim_path.exists():
        buf = sim_path.read_bytes()
        require(len(buf) >= 16, f"{sim_path}: file is {len(buf)} bytes, too short for a header")
        version, n, k, total = (int(x) for x in np.frombuffer(buf, "<i4", count=4, offset=0))
        require(version == 1, f"{sim_path}: unknown format version {version}")
        require(n == n_tv, f"{sim_path}: {n} shows, tv.json has {n_tv}")
        require(total == sum_tv, f"{sim_path}: catalog checksum does not match tv.json")
        require(k > 0, f"{sim_path}: K {k} is not positive")
        require(len(buf) == 16 + 2 * n * k + n * k,
                f"{sim_path}: file size {len(buf)} does not match {n} shows x {k} neighbours; write was truncated")
        idx = np.frombuffer(buf, "<u2", count=n * k, offset=16)
        bad = (idx != 65535) & (idx >= n)
        require(not bool(bad.any()), f"{sim_path}: neighbour index outside the {n}-show catalog")

    if bridge_path.exists():
        buf = bridge_path.read_bytes()
        require(len(buf) >= 24, f"{bridge_path}: file is {len(buf)} bytes, too short for a header")
        version, nM, nT, k, sum_m, sum_t = (int(x) for x in np.frombuffer(buf, "<i4", count=6, offset=0))
        require(version == 1, f"{bridge_path}: unknown format version {version}")
        require(nM == len(movies), f"{bridge_path}: {nM} movies, movies.json has {len(movies)}")
        require(nT == n_tv, f"{bridge_path}: {nT} shows, tv.json has {n_tv}")
        require(sum_m == _checksum(m["id"] for m in movies), f"{bridge_path}: movie catalog checksum does not match")
        require(sum_t == sum_tv, f"{bridge_path}: TV catalog checksum does not match")
        require(k > 0, f"{bridge_path}: K {k} is not positive")
        require(len(buf) == 24 + 3 * k * (nM + nT),
                f"{bridge_path}: file size {len(buf)} does not match the catalogs; write was truncated")
        off = 24
        m2t = np.frombuffer(buf, "<u2", count=nM * k, offset=off); off += 2 * nM * k
        t2m = np.frombuffer(buf, "<u2", count=nT * k, offset=off); off += 2 * nT * k
        require(not bool(((m2t != 65535) & (m2t >= nT)).any()),
                f"{bridge_path}: movie->TV index outside the {nT}-show catalog")
        require(not bool(((t2m != 65535) & (t2m >= nM)).any()),
                f"{bridge_path}: TV->movie index outside the {nM}-movie catalog")
    return f"{n_tv:,} shows"


def publish(stage: Path, dest: Path) -> list[str]:
    """Swap a validated staging directory into place, one entry at a time (never a half-written file)."""
    stage, dest = Path(stage), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for item in sorted(p for p in stage.iterdir() if not p.name.endswith(".old")):
        target, old = dest / item.name, dest / (item.name + ".old")
        if target.exists():
            os.replace(target, old)
        os.replace(item, target)
        if old.is_dir():
            shutil.rmtree(old)
        elif old.exists():
            old.unlink()
        moved.append(item.name)
    shutil.rmtree(stage, ignore_errors=True)
    return moved


def main(argv=None):
    target = Path((argv or sys.argv[1:] or [str(STATIC)])[0])
    try:
        print(check_static(target))
    except SchemaError as e:
        raise SystemExit(f"FAIL: {e}") from None


if __name__ == "__main__":
    main()
