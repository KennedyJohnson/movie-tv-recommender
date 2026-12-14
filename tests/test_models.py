"""Pruning and EASE export-format tests (stdlib unittest, run from the repo root).

    .venv/bin/python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recsys.models import EASE, prune_topk


class PruneTopkTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.B = rng.normal(size=(20, 15)).astype(np.float32)
        self.k = 4

    def test_rows_keep_the_strongest_weights(self):
        out = prune_topk(self.B, self.k, axis=1)
        self.assertEqual(out.shape, self.B.shape)
        self.assertEqual(out.dtype, np.float32)
        dense = out.toarray()
        for i in range(self.B.shape[0]):
            kept = np.flatnonzero(dense[i])
            self.assertLessEqual(len(kept), self.k)
            want = np.argsort(-np.abs(self.B[i]))[:self.k]
            np.testing.assert_array_equal(np.sort(kept), np.sort(want))
            np.testing.assert_allclose(dense[i, kept], self.B[i, kept], rtol=1e-6)

    def test_columns_keep_the_strongest_weights(self):
        out = prune_topk(self.B, self.k, axis=0).toarray()
        for j in range(self.B.shape[1]):
            kept = np.flatnonzero(out[:, j])
            self.assertLessEqual(len(kept), self.k)
            want = np.argsort(-np.abs(self.B[:, j]))[:self.k]
            np.testing.assert_array_equal(np.sort(kept), np.sort(want))

    def test_k_larger_than_the_matrix_keeps_everything(self):
        out = prune_topk(self.B, 99, axis=1).toarray()
        np.testing.assert_allclose(out, self.B, rtol=1e-6)


class EasePruningTest(unittest.TestCase):
    def fit(self, **kw):
        rng = np.random.default_rng(11)
        n_users, n_items = 40, 12
        users = rng.integers(0, n_users, 300)
        items = rng.integers(0, n_items, 300)
        ratings = rng.integers(1, 6, 300).astype(np.float32)
        return EASE(reg=1.0, **kw).fit(users, items, ratings, n_users, n_items, verbose=False), (
            users, items, ratings)

    def test_rows_are_pruned_to_k(self):
        model, _ = self.fit()
        model.prune(3, axis=1)
        self.assertEqual(model.B.format, "csr")
        self.assertLessEqual(model.B.getnnz(axis=1).max(), 3)

    def test_pruning_is_sweepable_and_reversible(self):
        model, _ = self.fit()
        dense = model.dense_B.copy()
        model.prune(3, axis=1, pop_beta=0.25)
        model.prune(None)
        np.testing.assert_array_equal(model.B, dense)  # back to the untrimmed weights

    def test_scores_equal_the_exported_matrix_product(self):
        """The site sums the weight rows of the rated movies, so item_scores must equal
        X @ B over the modelled movies -- including after pruning."""
        model, (users, items, ratings) = self.fit(min_rating=3.5)
        model.prune(3, axis=1)
        batch = np.arange(6)
        scores = model.item_scores(batch)
        self.assertEqual(scores.shape, (len(batch), 12))
        self.assertTrue(np.isneginf(scores[:, [c for c in range(12) if c not in model.cols]]).all())
        for row, user in enumerate(batch):
            rated = items[(users == user) & (ratings >= 3.5)]
            want = np.zeros(len(model.cols), dtype=np.float64)
            for movie in rated:
                pos = np.flatnonzero(model.cols == movie)
                if pos.size:  # unwatched or filtered movies contribute nothing
                    want += model.B.getrow(pos[0]).toarray().ravel()
            np.testing.assert_allclose(scores[row, model.cols], want, rtol=1e-5, atol=1e-5)

    def test_pop_beta_scales_columns_by_popularity(self):
        users = np.zeros(6, np.int32)
        items = np.array([0, 0, 1, 1, 1, 2], np.int32)  # item 0 twice, 1 three times, 2 once
        ratings = np.full(6, 4.0, np.float32)
        plain = EASE(reg=1.0).fit(users, items, ratings, 3, 4, verbose=False)
        damped = EASE(reg=1.0).fit(users, items, ratings, 3, 4, verbose=False).prune(None, 1, 0.5)
        counts = np.bincount(items, minlength=4).astype(float)
        model_counts = counts[plain.cols]  # model column order is by descending popularity
        scale = np.ones(len(model_counts))
        pos = model_counts > 0
        scale[pos] = (model_counts[pos] / model_counts[pos].mean()) ** -0.5
        want = np.asarray(plain.B) * scale[None, :]
        np.testing.assert_allclose(np.asarray(damped.B), want, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
