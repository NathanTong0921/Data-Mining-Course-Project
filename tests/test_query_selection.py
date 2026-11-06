"""Oracle-known selection examples; no labels, model fitting or experiments."""
from copy import deepcopy
import inspect
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from project.query_selection import (
    CANDIDATE_LIMIT, REFERENCE_BLOCK_SIZE, FrozenRuleSelector,
)


def make_selector(features, lf=None, *, seed=11, policy="disagreement_diversity", order=None, ids=None):
    features = sparse.csr_matrix(features, dtype=float)
    n = features.shape[0]
    if lf is None:
        lf = np.tile([0, 1], (n, 1))
    return FrozenRuleSelector([f"id{i}" for i in range(n)] if ids is None else ids,
        features, lf, seed=seed, policy=policy,
        random_order=np.arange(n) if order is None else order)


class QuerySelectionTests(unittest.TestCase):
    def test_disagreement_matches_hand_calculated_voting_boundaries(self):
        lf = [[-1, -1, -1, -1], [0, -1, -1, -1], [1, 1, 1, 1],
              [0, 1, -1, -1], [1, 1, 1, 0], [0, 0, 1, -1]]
        selector = make_selector(np.eye(6), lf)
        self.assertTrue(np.isnan(selector.disagreement[0]))
        np.testing.assert_allclose(selector.disagreement[1:], [0, 0, 1, .5, 2 / 3])
        np.testing.assert_array_equal(selector.uncovered_mask, [True, False, False, False, False, False])
        result = selector.select([], 1, batch_index=1)
        self.assertIsNone(result["record"]["candidates"]["disagreement"][0])
        json.dumps(result, allow_nan=False)

    def test_cosine_greedy_uses_paid_and_previous_selected_with_zero_suppression(self):
        selector = make_selector([[1, 0], [1, 0], [0, 1], [0, 0], [1, 1]])
        result = selector.select(["id0"], 2, batch_index=1)
        self.assertEqual(result["selected_ids"], ["id2", "id4"])
        sequence = result["record"]["selection_sequence"]
        self.assertAlmostEqual(sequence[0]["diversity"], 1)
        self.assertAlmostEqual(sequence[1]["diversity"], 1 - 1 / np.sqrt(2))
        window_ids = result["record"]["candidates"]["shortlist_windows"][0]["shortlist_ids"]
        first_scores = dict(zip(window_ids, sequence[0]["diversity_scores"]))
        self.assertEqual(first_scores["id1"], 0)  # Duplicate of a paid feature vector.
        self.assertEqual(first_scores["id3"], 0)  # A zero vector is not novel.
        self.assertIsNone(sequence[1]["diversity_scores"][window_ids.index("id2")])

    def test_uncovered_is_selected_first_and_changes_covered_reference(self):
        features = [[1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [1, 0]]
        lf = [[-1, -1]] + [[0, 1]] * 5
        result = make_selector(features, lf).select([], 5, batch_index=1)
        self.assertEqual(result["selected_ids"][:2], ["id0", "id2"])
        sequence = result["record"]["selection_sequence"]
        self.assertEqual(sequence[0]["reason"], "uncovered_random_quota")
        self.assertEqual(sequence[1]["diversity"], 1)
        ids = result["record"]["candidates"]["shortlist_windows"][0]["shortlist_ids"]
        self.assertEqual(dict(zip(ids, sequence[1]["diversity_scores"]))["id1"], 0)

    def test_both_quota_transfers_and_pool_exhaustion(self):
        # uncovered, covered, requested, selected uncovered, selected covered, shortfall
        cases = [(2, 12, 10, 2, 8, 0), (0, 12, 10, 0, 10, 0),
                 (1, 12, 10, 1, 9, 0), (10, 3, 10, 7, 3, 0),
                 (3, 0, 10, 3, 0, 7), (1, 2, 10, 1, 2, 7), (5, 2, 4, 2, 2, 0)]
        for n_uncovered, n_covered, request, expected_u, expected_c, shortfall in cases:
            with self.subTest(uncovered=n_uncovered, covered=n_covered, request=request):
                n = n_uncovered + n_covered
                lf = [[-1, -1]] * n_uncovered + [[0, 1]] * n_covered
                result = make_selector(np.eye(n), lf).select([], request, batch_index=2)
                record = result["record"]
                self.assertEqual(record["quota"]["uncovered_requested"], request // 5)
                self.assertEqual(record["quota"]["uncovered_selected"], expected_u)
                self.assertEqual(record["quota"]["covered_selected"], expected_c)
                self.assertEqual(record["shortfall"], shortfall)
                self.assertEqual(len(result["selected_ids"]), expected_u + expected_c)
                self.assertEqual(len(set(result["selected_ids"])), len(result["selected_ids"]))
                self.assertTrue(all(pos < n_uncovered for pos in result["selected_positions"][:expected_u]))

    def test_zero_requested_and_empty_or_fully_paid_pool(self):
        selector = make_selector(np.eye(3))
        result = selector.select([], 0, batch_index=0)
        self.assertEqual(result["selected_ids"], [])
        self.assertEqual(result["record"]["shortfall"], 0)
        self.assertFalse(result["record"]["exhausted"])
        result = selector.select(list(selector.ids), 10, batch_index=1)
        self.assertEqual(result["selected_ids"], [])
        self.assertEqual(result["record"]["shortfall"], 10)
        self.assertTrue(result["record"]["exhausted"])
        empty = make_selector(sparse.csr_matrix((0, 0)), np.empty((0, 2), dtype=int))
        self.assertEqual(empty.select([], 3, batch_index=1)["record"]["shortfall"], 3)

    def test_random_policy_exactly_follows_supplied_v2_permutation(self):
        order = [4, 1, 3, 0, 2]
        selector = make_selector(np.eye(5), policy="random", order=order)
        first = selector.select(["id1", "id0"], 2, batch_index=1)
        self.assertEqual(first["selected_positions"], [4, 3])
        second = selector.select(["id1", "id0"] + first["selected_ids"], 2, batch_index=2)
        self.assertEqual(second["selected_positions"], [2])
        self.assertEqual(second["record"]["shortfall"], 1)
        self.assertIsNone(first["record"]["quota"])
        other_seed = make_selector(np.eye(5), policy="random", order=order, seed=999)
        self.assertEqual(other_seed.select(["id1", "id0"], 2, batch_index=88)["selected_ids"], first["selected_ids"])

    def test_batch_exclusion_is_by_id_and_does_not_drop_unpaid_duplicate_texts(self):
        selector = make_selector([[1, 0], [1, 0], [1, 0], [0, 1]], policy="random")
        result = selector.select(["id0"], 10, batch_index=3)
        self.assertEqual(result["selected_ids"], ["id1", "id2", "id3"])
        self.assertEqual(result["record"]["paid_ids_before"], ["id0"])
        self.assertEqual(result["record"]["shortfall"], 7)

    def test_repeatable_ties_independent_of_policy_execution_and_call_history(self):
        selector = make_selector(np.ones((16, 2)))
        expected = selector.select(["id0"], 5, batch_index=3)
        make_selector(np.ones((16, 2)), policy="random").select(["id0"], 5, batch_index=3)
        selector.select(["id1", "id2", "id3"], 4, batch_index=99)
        actual = make_selector(np.ones((16, 2))).select(["id0"], 5, batch_index=3)
        self.assertEqual(actual["selected_ids"], expected["selected_ids"])
        self.assertEqual(actual["record"]["rng_provenance"], expected["record"]["rng_provenance"])
        self.assertEqual(selector.select(["id0"], 5, batch_index=3)["selected_ids"], expected["selected_ids"])
        purposes = expected["record"]["rng_provenance"]
        self.assertEqual(len({item["derived_seed_hex"] for item in purposes}), 3)
        other = selector.select(["id0"], 5, batch_index=4)
        self.assertNotEqual(other["record"]["rng_provenance"], purposes)

    def test_no_global_numpy_rng_side_effects(self):
        before = deepcopy(np.random.get_state())
        make_selector(np.eye(8)).select([], 5, batch_index=1)
        make_selector(np.eye(8), policy="random").select([], 5, batch_index=1)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_shortlist_prefers_disagreement_and_is_bounded(self):
        n = CANDIDATE_LIMIT + 2
        lf = np.tile([0, 1, -1, -1], (n, 1))
        lf[-2:] = [[0, 0, 0, 1], [0, -1, -1, -1]]
        selector = make_selector(sparse.csr_matrix(np.ones((n, 1))), lf)
        result = selector.select([], 1, batch_index=1)
        candidates = result["record"]["candidates"]
        self.assertEqual(len(candidates["remaining_ids"]), n)
        self.assertEqual(len(candidates["covered_shortlist_ids"]), CANDIDATE_LIMIT)
        self.assertEqual(set(candidates["covered_shortlist_positions"]), set(range(CANDIDATE_LIMIT)))
        self.assertNotIn(result["selected_positions"][0], [n - 1, n - 2])

    def test_shortlist_boundary_ties_are_replayable_and_use_rank_order(self):
        n = CANDIDATE_LIMIT + 3
        selector = make_selector(sparse.csr_matrix(np.ones((n, 1))))
        record = selector.select([], 1, batch_index=7)["record"]
        window = record["candidates"]["shortlist_windows"][0]
        self.assertEqual(len(window["shortlist_ids"]), CANDIDATE_LIMIT)
        self.assertEqual(window["disagreement_tie_ranks"], sorted(window["disagreement_tie_ranks"]))
        self.assertEqual(window["disagreement_tie_ranks"], list(range(CANDIDATE_LIMIT)))
        replay = make_selector(sparse.csr_matrix(np.ones((n, 1)))).select([], 1, batch_index=7)
        self.assertEqual(replay["record"]["candidates"], record["candidates"])

    def test_cosine_allocation_is_blocked_for_large_paid_reference(self):
        n = CANDIDATE_LIMIT + 305
        selector = make_selector(sparse.csr_matrix(np.ones((n, 1))))
        shapes = []
        implementation = FrozenRuleSelector._similarity

        def checked(candidates, references):
            shapes.append((candidates.shape[0], references.shape[0]))
            self.assertLessEqual(candidates.shape[0], CANDIDATE_LIMIT)
            self.assertLessEqual(references.shape[0], REFERENCE_BLOCK_SIZE)
            return implementation(candidates, references)

        with patch.object(FrozenRuleSelector, "_similarity", staticmethod(checked)):
            result = selector.select([f"id{i}" for i in range(300)], 2, batch_index=1)
        self.assertEqual(len(result["selected_ids"]), 2)
        self.assertEqual(shapes[:3], [(2000, 128), (2000, 128), (2000, 44)])
        self.assertIn((2000, 1), shapes)

    def test_large_batch_consumes_disjoint_bounded_shortlists_on_exhaustion(self):
        # Shrink the same window constant to exercise rollover without huge logs.
        selector = make_selector(np.eye(7))
        with patch("project.query_selection.CANDIDATE_LIMIT", 3):
            result = selector.select([], 10, batch_index=1)
        self.assertEqual(set(result["selected_positions"]), set(range(7)))
        self.assertEqual(result["record"]["shortfall"], 3)
        windows = result["record"]["candidates"]["shortlist_windows"]
        self.assertEqual([len(window["shortlist_ids"]) for window in windows], [3, 3, 1])

    def test_frozen_inputs_and_public_copies_resist_external_mutation(self):
        features = sparse.csr_matrix([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])
        lf = np.tile([0, 1], (4, 1))
        ids, order = ["a", "b", "c", "d"], [0, 1, 2, 3]
        selector = FrozenRuleSelector(ids, features, lf, seed=7, policy="disagreement_diversity", random_order=order)
        before = selector.select(["a"], 2, batch_index=1)
        features.data[:] = 9
        lf[:] = -1  # A caller repairing rules must not alter selection scores.
        ids[0], order[0] = "changed", 3
        self.assertEqual(selector.select(["a"], 2, batch_index=1)["selected_ids"], before["selected_ids"])
        with self.assertRaises(ValueError):
            selector.lf_matrix[0, 0] = 1
        with self.assertRaises(ValueError):
            selector.features_csr.data[:] = 0
        exposed = selector.lf_matrix
        exposed.setflags(write=True)
        exposed[:] = -1
        exposed_features = selector.features_csr
        exposed_features.data.setflags(write=True)
        exposed_features.data[:] = 0
        np.testing.assert_allclose(selector.disagreement, np.ones(4))
        self.assertEqual(selector.select(["a"], 2, batch_index=1)["selected_ids"], before["selected_ids"])

    def test_zero_feature_columns_and_extreme_finite_values_are_defined(self):
        selector = make_selector(sparse.csr_matrix((3, 0)))
        result = selector.select([], 2, batch_index=1)
        self.assertTrue(all(step["diversity"] == 0 for step in result["record"]["selection_sequence"]))
        selector = make_selector([[1e308, 0], [0, 5e-324], [1e308, 1e308]])
        result = selector.select(["id0"], 1, batch_index=1)
        self.assertEqual(result["selected_ids"], ["id1"])
        self.assertEqual(result["record"]["selection_sequence"][0]["diversity"], 1)

    def test_rejects_invalid_constructor_inputs(self):
        base = dict(ids=["a", "b"], features_csr=sparse.eye(2, format="csr"),
                    lf_matrix=np.array([[0, 1], [1, 0]]), seed=1,
                    policy="disagreement_diversity", random_order=[0, 1])
        cases = [dict(ids=["a", "a"]), dict(features_csr=sparse.eye(2, format="csc")),
                 dict(features_csr=sparse.csr_matrix([[1., -1.], [0., 1.]])),
                 dict(features_csr=sparse.csr_matrix([[np.nan, 0], [0, 1]])),
                 dict(features_csr=sparse.csr_matrix([[np.inf, 0], [0, 1]])),
                 dict(features_csr=sparse.eye(3, format="csr")), dict(lf_matrix=[[0, 1]]),
                 dict(lf_matrix=[[0, 2], [1, 0]]), dict(random_order=[0, 0]),
                 dict(random_order=[0., 1.]), dict(random_order=[0, 2]), dict(seed=-1),
                 dict(policy="uncertainty")]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                FrozenRuleSelector(**{**base, **change})

    def test_rejects_unknown_duplicate_paid_ids_and_invalid_batch_parameters(self):
        selector = make_selector(np.eye(3))
        for paid, size, index in [(["unknown"], 1, 1), (["id0", "id0"], 1, 1),
                                  ([], -1, 1), ([], 1.5, 1), ([], 1, -1), ([], True, 1)]:
            with self.subTest(paid=paid, size=size, index=index), self.assertRaises(ValueError):
                selector.select(paid, size, batch_index=index)

    def test_public_api_has_no_gold_or_repaired_label_input(self):
        constructor = set(inspect.signature(FrozenRuleSelector).parameters)
        self.assertEqual(constructor, {"ids", "features_csr", "lf_matrix", "seed", "policy", "random_order"})
        self.assertEqual(set(inspect.signature(FrozenRuleSelector.select).parameters),
                         {"self", "paid_ids", "batch_size", "batch_index"})


if __name__ == "__main__":
    unittest.main()
