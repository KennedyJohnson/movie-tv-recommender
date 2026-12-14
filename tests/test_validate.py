"""Schema checks: a minimal valid export/artifact passes, each corruption fails with a clear message.

    .venv/bin/python -m unittest discover -s tests
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recsys import validate

MOVIES = [
    {"id": 1, "title": "One", "year": 1999, "genres": ["Drama"], "tmdb": 11, "imdb": "tt0000001",
     "poster": "/1.jpg", "n": 100, "avg": 4.1},
    {"id": 2, "title": "Two", "year": 2005, "genres": [], "tmdb": 22, "imdb": None,
     "poster": "/2.jpg", "n": 50, "avg": 3.5},
    {"id": 3, "title": "Three", "year": None, "genres": ["Comedy"], "tmdb": 33, "imdb": "tt0000003",
     "poster": "/3.jpg", "n": 20, "avg": 4.8},
]


def write_shard(path: Path, rows, indices, data):
    """rows: indptr length (nrows+1); indices/data: per-row column/value lists."""
    cols = [c for row in indices for c in row]
    vals = [v for row in data for v in row]
    with open(path, "wb") as f:
        np.array([len(rows) - 1, len(cols)], np.int32).tofile(f)
        np.array(rows, np.int32).tofile(f)
        np.array(cols, np.int32).tofile(f)
        np.array(vals, np.float32).tofile(f)


def write_export(root: Path, shard=2, movies=None, indices_ok=True) -> Path:
    movies = MOVIES if movies is None else movies
    out = root / "data"
    (out / "ease").mkdir(parents=True)
    (out / "movies.json").write_text(json.dumps(movies))
    (out / "meta.json").write_text(json.dumps({"shard": shard, "min_rating": 3.5,
                                               "updated": "2026-10-12T01:34:26Z"}))
    (out / "source_modified.txt").write_text("Mon, 12 Oct 2026 01:00:00 GMT")
    for s, start in enumerate(range(0, len(movies), shard)):
        rows = [0]
        idx, vals = [], []
        for i in range(start, min(start + shard, len(movies))):
            idx.append([0, 1] if indices_ok else [1, len(movies) + 5])
            rows.append(rows[-1] + 2)
            vals.append([0.5, 0.25])
        write_shard(out / "ease" / f"{s}.bin", rows, idx, vals)
    return out


class StaticChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def assertFails(self, needle, **kw):
        out = write_export(self.tmp, **kw)
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn(needle, str(ctx.exception))

    def test_valid_export_passes(self):
        self.assertTrue(validate.check_static(write_export(self.tmp)).startswith("ok: "))

    def test_missing_meta_key_fails(self):
        out = write_export(self.tmp)
        meta = json.loads((out / "meta.json").read_text())
        del meta["shard"]
        (out / "meta.json").write_text(json.dumps(meta))
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("shard", str(ctx.exception))

    def test_truncated_shard_fails(self):
        out = write_export(self.tmp)
        p = out / "ease" / "0.bin"
        p.write_bytes(p.read_bytes()[:-6])
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("truncated", str(ctx.exception))

    def test_missing_shard_fails(self):
        out = write_export(self.tmp)
        (out / "ease" / "1.bin").unlink()
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("expected shards", str(ctx.exception))

    def test_shard_column_out_of_catalog_fails(self):
        self.assertFails("outside the", indices_ok=False)

    def test_bad_average_rating_fails(self):
        movies = json.loads(json.dumps(MOVIES))
        movies[0]["avg"] = 7
        self.assertFails("average rating", movies=movies)

    def test_duplicate_movie_id_fails(self):
        movies = json.loads(json.dumps(MOVIES))
        movies[1]["id"] = movies[0]["id"]
        self.assertFails("duplicate id", movies=movies)

    def test_stale_last_updated_is_accepted(self):
        """last_updated.json is the workflow's, not the exporter's; it must not break the export."""
        out = write_export(self.tmp)
        (out / "last_updated.json").write_text(json.dumps({"updated": "2026-01-01T00:00:00Z", "retrained": True}))
        self.assertTrue(validate.check_static(out).startswith("ok: "))

    def test_publish_replaces_files_and_clears_staging(self):
        stage, dest = self.tmp / "stage", self.tmp / "dest"
        (stage / "ease").mkdir(parents=True)
        (dest / "ease").mkdir(parents=True)
        (dest / "movies.json").write_text("old")
        (dest / "ease" / "0.bin").write_text("old")
        (stage / "movies.json").write_text("new")
        (stage / "ease" / "1.bin").write_text("new")
        validate.publish(stage, dest)
        self.assertEqual((dest / "movies.json").read_text(), "new")
        self.assertEqual((dest / "ease" / "1.bin").read_text(), "new")
        self.assertFalse((dest / "ease" / "0.bin").exists())  # the folder was replaced whole
        self.assertFalse(stage.exists())


class InputChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.base = self.tmp / "ml-latest"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, ratings=True, movies=True, links=True, bad_rating=False):
        import pandas as pd

        self.base.mkdir(exist_ok=True)
        ids = list(range(100))
        if ratings:
            # 1000 rows / 100 movies: over the row floors check_inputs applies
            pd.DataFrame({"userId": [i % 50 for i in range(1000)], "movieId": [ids[i % 100] for i in range(1000)],
                          "rating": [4.5] * 999 + ([9.0] if bad_rating else [0.5])}).to_parquet(
                self.base / "ratings.parquet")
        if movies:
            pd.DataFrame({"movieId": ids, "title": [f"Movie {i} (2000)" for i in ids],
                          "genres": ["Drama"] * 100}).to_parquet(self.base / "movies.parquet")
        if links:
            pd.DataFrame({"movieId": ids, "tmdbId": ids, "imdbId": ids}).to_parquet(self.base / "links.parquet")

    def test_valid_parquets_pass(self):
        self.write()
        self.assertTrue(validate.check_inputs("ml-latest", self.tmp).startswith("ok inputs: "))

    def test_missing_links_fails(self):
        self.write(links=False)
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_inputs("ml-latest", self.tmp)
        self.assertIn("links.parquet", str(ctx.exception))

    def test_rating_out_of_range_fails(self):
        self.write(bad_rating=True)
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_inputs("ml-latest", self.tmp)
        self.assertIn("rating range", str(ctx.exception))


class ArtifactChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, kind="ease", indptr=(0, 2, 3), indices=(1, 2, 1), n_movies=3):
        (self.tmp / "movies.json").write_text(json.dumps(MOVIES[:n_movies]))
        np.savez_compressed(self.tmp / "model.npz", kind=kind,
                            B_indptr=np.array(indptr, np.int64),
                            B_indices=np.array(indices, np.int32),
                            B_data=np.array([0.5] * len(indices), np.float32),
                            min_rating=np.float32(3.5))
        return self.tmp

    def test_valid_artifacts_pass(self):
        self.assertTrue(validate.check_artifacts(self.write()).startswith("ok artifacts: "))

    def test_wrong_model_kind_fails(self):
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_artifacts(self.write(kind="svdf"))
        self.assertIn("svdf", str(ctx.exception))

    def test_broken_indptr_fails(self):
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_artifacts(self.write(indptr=(0, 2, 9)))
        self.assertIn("B_indptr", str(ctx.exception))

    def test_index_past_catalog_fails(self):
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_artifacts(self.write(indices=(1, 2, 99)))
        self.assertIn("past the", str(ctx.exception))


SHOWS = [
    {"id": 169, "title": "Breaking Bad", "year": 2008, "genres": ["Drama", "Crime"],
     "tvmaze": 169, "imdb": "tt0903747", "poster": "https://static.tvmaze.com/1.jpg", "n": 100, "avg": 4.6},
    {"id": 82, "title": "Game of Thrones", "year": 2011, "genres": ["Drama", "Fantasy"],
     "tvmaze": 82, "imdb": "tt0944947", "poster": "https://static.tvmaze.com/2.jpg", "n": 100, "avg": 4.45},
]


def write_tv(out: Path, shows=None, bad_sum=False, truncate=False):
    shows = SHOWS if shows is None else shows
    (out / "tv.json").write_text(json.dumps(shows))
    n, k = len(shows), 2
    sum_tv = validate._checksum([s["id"] for s in shows])
    sum_m = validate._checksum(m["id"] for m in MOVIES)
    sim_header = np.array([1, n, k, sum_tv + int(bad_sum)], dtype="<i4")
    sim_idx = np.full(n * k, 65535, dtype="<u2")
    sim_idx[0] = 1
    sim_buf = sim_header.tobytes() + sim_idx.tobytes() + np.zeros(n * k, dtype="<u1").tobytes()
    bridge_header = np.array([1, len(MOVIES), n, k, sum_m, sum_tv + int(bad_sum)], dtype="<i4")
    m2t = np.full(len(MOVIES) * k, 65535, dtype="<u2"); m2t[0] = 0
    t2m = np.full(n * k, 65535, dtype="<u2"); t2m[0] = 0
    bridge_buf = (bridge_header.tobytes() + m2t.tobytes() + t2m.tobytes()
                  + np.zeros(len(MOVIES) * k, dtype="<u1").tobytes()
                  + np.zeros(n * k, dtype="<u1").tobytes())
    if truncate:
        sim_buf = sim_buf[:-1]
    (out / "tv_similar.bin").write_bytes(sim_buf)
    (out / "bridge.bin").write_bytes(bridge_buf)


class TvChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_valid_tv_export_passes(self):
        out = write_export(self.tmp)
        write_tv(out)
        self.assertIn("2 shows", validate.check_static(out))

    def test_bad_tv_checksum_fails(self):
        out = write_export(self.tmp)
        write_tv(out, bad_sum=True)
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("checksum", str(ctx.exception))

    def test_truncated_tv_similar_fails(self):
        out = write_export(self.tmp)
        write_tv(out, truncate=True)
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("tv_similar.bin", str(ctx.exception))

    def test_duplicate_show_id_fails(self):
        out = write_export(self.tmp)
        write_tv(out, shows=[SHOWS[0], SHOWS[0]])
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("duplicate id", str(ctx.exception))

    def test_tv_files_without_catalog_fail(self):
        out = write_export(self.tmp)
        (out / "tv_similar.bin").write_bytes(b"x" * 16)
        with self.assertRaises(validate.SchemaError) as ctx:
            validate.check_static(out)
        self.assertIn("without tv.json", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
