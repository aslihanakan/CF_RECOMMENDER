"""Exercise hybrid scoring and validation without fitting or loading models."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_hybrid_validation import metrics
from src.contract import CONTRACT_COLUMNS, ContractAdapter
from src.contract_cb import CBContractAdapter
from src.evaluation import TIE_BREAK_SEED, evaluate
from src.recommend import HybridModel, blend_scores, require_aligned_scores


class FixedScores:
    def __init__(self, values):
        self.values = np.array(values, dtype=float)

    def has_profile(self, user):
        return user in (0, 2)

    def score(self, user, candidates):
        return self.values[candidates]

    def score_from_items(self, liked, candidates):
        return self.values[candidates]


class HybridTests(unittest.TestCase):
    def setUp(self):
        interactions = csr_matrix([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 1, 0]])
        seen = csr_matrix([[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0]])
        shared = dict(popularity_model=FixedScores([5, 1, 3, 0, 2, 4]), interaction_matrix=interactions,
                      seen_matrix=seen, n_users=3, n_items=6)
        self.cf = ContractAdapter(FixedScores([2, 4, 9, 1, 3, 7]), **shared)
        self.cb = CBContractAdapter(FixedScores([.4, 0, .2, .9, .5, .1]), **shared)
        self.hybrid = HybridModel(self.cf, self.cb, alpha=.6)
        self.catalog = np.arange(6)

    def test_weights_and_cold_candidate_at_both_endpoints(self):
        cf, cb, known = [.2, 0], [.6, .9], [True, False]
        np.testing.assert_allclose(blend_scores(cf, cb, known, .25), [.5, .9])
        np.testing.assert_allclose(blend_scores(cf, cb, known, 0), cb)
        np.testing.assert_allclose(blend_scores(cf, cb, known, 1), [.2, .9])
        for alpha in (-.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                blend_scores(cf, cb, known, alpha)
        with self.assertRaises(ValueError):
            blend_scores(cf, cb, [True], .6)

    def test_live_scores_and_normalization(self):
        result = self.hybrid.score([0], self.catalog)
        self.assertEqual(result.columns.tolist(), CONTRACT_COLUMNS)
        self.assertEqual(result.item_idx.tolist(), [2, 3, 4, 5])
        self.assertEqual(result.cf_known.tolist(), [True, False, True, False])
        np.testing.assert_allclose(result.score, [.65, 1, .2, 0])

    def test_offline_keeps_target_and_aligns_batch(self):
        candidates = [[3, 2, 4], [5, 3, 1]]
        result = self.hybrid.score([0, 2], candidates, mode="offline", target_items=[3, 5])
        self.assertEqual(result.user_idx.tolist(), [0, 0, 0, 2, 2, 2])
        self.assertEqual(result.item_idx.tolist(), [3, 2, 4, 5, 3, 1])
        self.assertTrue(result.score.between(0, 1).all())

    def test_misaligned_rows_are_rejected_instead_of_blended(self):
        content = self.cb.score([0], self.catalog)
        collaborative = self.cf.score([0], self.catalog)
        for field in ("user_idx", "item_idx", "cf_known"):
            broken = collaborative.copy()
            broken[field] = broken[field].to_numpy()[::-1] if field != "user_idx" else 2
            with self.assertRaisesRegex(ValueError, field):
                require_aligned_scores(broken, content)
        with patch.object(self.cf, "score", return_value=collaborative.iloc[::-1]):
            with self.assertRaisesRegex(ValueError, "item_idx"):
                self.hybrid.score([0], self.catalog)

    def test_unknown_and_unprofiled_users_use_popularity(self):
        with self.assertWarns(UserWarning):
            unknown = self.hybrid.score([-1], self.catalog)
        np.testing.assert_allclose(unknown.score, [1, .2, .6, 0, .4, .8])
        mixed = self.hybrid.score([0, 1], self.catalog)
        fallback = mixed[mixed.user_idx == 1]
        self.assertEqual(fallback.item_idx.tolist(), [0, 1, 2, 3, 4])
        np.testing.assert_allclose(fallback.score, [1, .2, .6, 0, .4])

    def test_onboarding_exclusions_and_fallbacks(self):
        result = self.hybrid.score_from_items([0, 3], self.catalog)
        self.assertEqual(result.user_idx.unique().tolist(), [-1])
        self.assertEqual(result.item_idx.tolist(), [1, 2, 4, 5])
        np.testing.assert_allclose(result.score, [0, .76, .4, .2])
        cold_only = self.hybrid.score_from_items([3], self.catalog)
        self.assertTrue(cold_only.equals(self.cb.score_from_items([3], self.catalog)))
        with self.assertWarns(UserWarning):
            fallback = self.hybrid.score_from_items([-1], self.catalog)
        np.testing.assert_allclose(fallback.score, [1, .2, .6, 0, .4, .8])

    def test_ranked_recommendations_are_unique_and_remove_seen_items(self):
        ranked = self.hybrid.recommend_for_user(0, k=3, candidates=[5, 4, 1, 3, 3, 2, 0])
        self.assertEqual([row["item_idx"] for row in ranked], [3, 2, 4])
        self.assertEqual([row["rank"] for row in ranked], [1, 2, 3])
        self.assertEqual(set(ranked[0]), {"rank", "item_idx", "score", "cf_known"})
        self.assertFalse(ranked[0]["cf_known"])

    def test_ranked_preferences_exclude_selected_and_invalid_candidates(self):
        with self.assertWarns(UserWarning):
            ranked = self.hybrid.recommend_from_items([0, 3], k=10, candidates=[0, 2, 3, 4, 4, -1])
        self.assertEqual([row["item_idx"] for row in ranked], [2, 4])
        self.assertEqual(self.hybrid.recommend_for_user(0, candidates=[]), [])
        with self.assertRaises(ValueError):
            self.hybrid.recommend_for_user(0, k=0)


class ValidationTests(unittest.TestCase):
    def test_metrics_match_existing_evaluator_without_a_cold_penalty(self):
        candidates = np.arange(30).reshape(2, 15)
        scores = np.array([[0] * 15, [2, *range(1, 15)]], dtype=float)
        noise = np.random.default_rng(TIE_BREAK_SEED).random(scores.shape) * 1e-10
        common = metrics(candidates, scores, noise)
        original = evaluate(lambda user, _: scores[user], dict(enumerate(candidates)), verbose=False)["overall"]
        for key, previous in [("hr_at_10", "hit_rate"), ("ndcg_at_10", "ndcg"),
                              ("precision_at_10", "precision"), ("recall_at_10", "recall"),
                              ("pool_coverage_at_10_pct", "coverage_pct"), ("pool_unique_items", "coverage_n")]:
            self.assertAlmostEqual(common[key], original[previous])

    def test_unsupported_cold_target_does_not_rank_but_cb_target_can(self):
        candidates = np.arange(12).reshape(1, -1)
        scores = np.full(candidates.shape, -np.inf)
        scores[0, 2:4] = [.6, .2]
        noise = np.zeros(scores.shape)
        pure = metrics(candidates, scores, noise)
        self.assertEqual(pure["hr_at_10"], 0)
        self.assertEqual(pure["pool_unique_items"], 2)
        scores[0, 0] = .9
        self.assertEqual(metrics(candidates, scores, noise)["ndcg_at_10"], 1)


if __name__ == "__main__":
    unittest.main()
