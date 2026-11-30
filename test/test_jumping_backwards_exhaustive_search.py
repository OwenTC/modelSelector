"""Regression checks for the packed jumping-backwards search."""

import unittest
from unittest.mock import patch

from modelSelector.criterion import AIC_c
from modelSelector.model import SalientModelBase
from modelSelector.result import ModelSelectionResult
from modelSelector.selection_aglorithm.jumping_backwards_exhaustive_search import (
    _CandidateSpace,
    jumping_backwards_exhaustive_search,
)


class ScoredModel(SalientModelBase):
    """A nested objective whose optimum is easy to compute exhaustively."""

    def fit(self, *, scores, visits):
        self.nll = scores[self.id]
        visits.append(self.id)

    def get_submodel_saliencies(self):
        return [(index, 1 / self.n_params) for index in self.parameter_indices_free]


class AICcModel(ScoredModel):
    n_data = 100


class PackedSearchTests(unittest.TestCase):
    def test_aicc_bounds_count_an_always_fitted_parameter(self):
        class ModelWithBasalRate(ScoredModel):
            def __init__(self, model_id):
                super().__init__(model_id)
                self.n_params += 1

            def fit(self, **kwargs):
                super().fit(**kwargs)
                self.n_data = 7

        scores = {f"M_{mask:03b}": 8.0 * (not mask & 4) + 5.5 * (not mask & 2)
                  for mask in range(8)}
        visits = []
        criterion = AIC_c()
        full = ModelWithBasalRate("M_111")
        full.fit(scores=scores, visits=visits)
        initial = ModelSelectionResult()
        initial[full.id] = criterion(full)
        initial["M_100"] = 18.0

        result, _ = jumping_backwards_exhaustive_search(
            full, criterion=criterion, result=initial, scores=scores, visits=visits,
        )
        self.assertEqual(result.get_best_model(), ("M_110", 14.0))

    def test_candidate_membership_and_size_limit(self):
        space = _CandidateSpace(5)
        self.assertEqual(len(space.pending), 4)
        space.exclude_submodels(0b10111, 0, 2)
        self.assertNotIn(0b10110, space)
        self.assertNotIn(0b00110, space)
        self.assertIn(0b01010, space)
        self.assertIn(0b10000, space)
        space.max_size = 1
        self.assertNotIn(0b01010, space)
        self.assertEqual(list(space.remaining()), [16, 8, 4, 2, 1, 0])

    def test_bulk_exclusion_skips_all_completions_of_a_branch(self):
        space = _CandidateSpace(20)
        witness = (1 << 19) - 1
        space.exclude_submodels(witness, 9, 10)
        self.assertEqual(space.bulk_exclusions[9], [witness])
        child = (1 << 9) - 1
        self.assertNotIn(child, space)
        self.assertFalse(space.pending[child >> 3] & (1 << (child & 7)))
        self.assertEqual(list(space._remaining_at_size(0, witness, 9, 9)), [])
        self.assertIn((1 << 19) | ((1 << 8) - 1), space)

    def test_pending_submodel_check_reaches_below_immediate_children(self):
        space = _CandidateSpace(3)
        space.discard(0b100)
        space.discard(0b010)
        self.assertTrue(space.has_pending_submodels(0b110))
        space.discard(0)
        self.assertFalse(space.has_pending_submodels(0b110))

    def test_pending_submodel_check_starts_at_the_smallest_size(self):
        space = _CandidateSpace(5)
        mask = 0b11110
        with patch.object(space, "_remaining_at_size", wraps=space._remaining_at_size) as visit:
            self.assertTrue(space.has_pending_submodels(mask))
        visit.assert_called_once_with(0, mask, 0, 0)

    def test_search_follows_the_best_new_deletion_even_when_its_score_is_worse(self):
        weights = ((8, 1.5), (4, 1.2), (2, 1.8), (1, 1.7))
        scores = {
            f"M_{mask:04b}": sum((cost for bit, cost in weights if not mask & bit), 0.0)
            for mask in range(16)
        }
        visits = []
        result, _ = jumping_backwards_exhaustive_search(
            ScoredModel("M_1111"), scores=scores, visits=visits,
        )

        # M_1011 has the lowest score among the deletions. Its children come next after the jump.
        self.assertEqual(visits[7:10], ["M_0011", "M_1001", "M_1010"])
        self.assertEqual(result.get_best_model(), ("M_1111", 8.0))

    def test_forward_pruning_extends_until_the_bound_stops_reaching_current_size(self):
        # Losing every parameter in a group incurs its cost.
        weights = ((0b11101, 1.5), (0b00111, 0.5), (0b10010, 0.5))
        scores = {
            f"M_{mask:05b}": sum((cost for group, cost in weights if not mask & group), 0.0)
            for mask in range(32)
        }
        visits = []
        result, _ = jumping_backwards_exhaustive_search(
            ScoredModel("M_11111"), scores=scores, visits=visits,
        )

        first_extension = visits.index("M_00101")
        self.assertEqual(visits[first_extension:first_extension + 2], ["M_00101", "M_00111"])
        self.assertNotIn("M_00011", visits)  # No pending submodels.
        self.assertNotIn("M_10011", visits)  # An earlier bound stopped this chain.
        self.assertEqual(result.get_best_model(), ("M_10000", 3.0))

    def test_forward_pruning_uses_the_smallest_fitted_supermodel_ranking(self):
        class RankedModel(ScoredModel):
            def get_submodel_saliencies(self, *, saliency):
                assert saliency == "hessian"
                values = (5, 4, 3, 2, 1) if self.id == "M_11111" else (1, 2, 3, 4, 5)
                return [(index, values[index]) for index in self.parameter_indices_free]

        weights = ((0b11100, 0.25), (0b00011, 0.5), (0b01100, 0.75), (0b11000, 1.5))
        scores = {
            f"M_{mask:05b}": sum((cost for group, cost in weights if not mask & group), 0.0)
            for mask in range(32)
        }
        visits = []
        jumping_backwards_exhaustive_search(
            RankedModel("M_11111"), saliency="hessian", scores=scores, visits=visits,
        )

        # The ranking of M_10111 adds 00010 to M_10100 before 00001.
        start = visits.index("M_10100")
        self.assertEqual(visits[start + 1:start + 3], ["M_00100", "M_10110"])

    def test_aicc_prunes_empty_model_only_when_it_cannot_win(self):
        for penalty, expect_empty_fit in ((10.0, False), (0.25, True)):
            with self.subTest(penalty=penalty):
                scores = {"M_11": 0.0, "M_10": 0.0, "M_01": penalty, "M_00": penalty}
                visits = []
                result, _ = jumping_backwards_exhaustive_search(
                    AICcModel("M_11"), criterion=AIC_c(), scores=scores, visits=visits,
                )

                self.assertIn("M_01", visits)
                self.assertEqual("M_00" in visits, expect_empty_fit)
                self.assertEqual(result.get_best_model()[0], "M_00" if expect_empty_fit else "M_10")

    def test_sparse_search_matches_brute_force_without_duplicate_fits(self):
        weights = {0: 3.0, 2: 0.2, 3: 0.3, 5: 4.0}
        scores = {
            f"M_{mask:06b}": sum(
                (weight for index, weight in weights.items() if not mask & (32 >> index)), 0.0
            )
            for mask in range(64) if mask & ~0b101101 == 0
        }
        expected_id = min(scores, key=lambda model_id: scores[model_id] + model_id.count("1"))

        for record_exclusions in (False, True):
            visits = []
            result, _ = jumping_backwards_exhaustive_search(
                ScoredModel("M_101101"), scores=scores, visits=visits,
                record_exclusions=record_exclusions,
            )
            self.assertEqual(result.get_best_model()[0], expected_id)
            self.assertEqual(len(visits), len(set(visits)))
            self.assertEqual(result.n_fitted_models, len(visits))
            if record_exclusions:
                self.assertEqual(result.keys(), scores.keys())
                self.assertIn(None, result.values())
            else:
                self.assertEqual(set(result), set(visits))

    def test_jump_skips_an_existing_exclusion(self):
        scores = {"M_11": 0.0, "M_01": 0.5, "M_10": 3.0, "M_00": 3.5}
        visits = []
        full = ScoredModel("M_11")
        full.fit(scores=scores, visits=visits)
        result = ModelSelectionResult()
        result["M_11"] = 4.0
        result["M_10"] = None
        result, _ = jumping_backwards_exhaustive_search(
            full, result=result, scores=scores, visits=visits,
        )
        self.assertEqual(result.get_best_model()[0], "M_01")
        self.assertIsNone(result["M_10"])
        self.assertNotIn("M_10", visits)

    def test_new_exclusions_do_not_skip_siblings_but_still_apply_to_the_jump(self):
        class RankedModel(ScoredModel):
            def get_submodel_saliencies(self):
                return [(index, 0.5 if index < 2 else 0.0) for index in self.parameter_indices_free]

        scores = {f"M_{mask:04b}": float(5 * (not mask & 8) + 6 * (not mask & 4)) for mask in range(16)}
        visits = []
        result, _ = jumping_backwards_exhaustive_search(
            RankedModel("M_1111"), scores=scores, visits=visits,
        )
        self.assertEqual(visits[:6], ["M_1111", "M_0111", "M_1011", "M_1101", "M_1110", "M_1100"])
        self.assertIsNone(result["M_1000"])
        self.assertEqual(result.get_best_model(), ("M_1100", 4.0))

    def test_every_deletion_precedes_the_jump(self):
        scores = {f"M_{mask:04b}": 1.5 * (4 - bin(mask).count("1")) for mask in range(16)}
        visits = []
        result, _ = jumping_backwards_exhaustive_search(
            ScoredModel("M_1111"), scores=scores, visits=visits,
        )
        self.assertEqual(visits[:6], ["M_1111", "M_0111", "M_1011", "M_1101", "M_1110", "M_1000"])
        self.assertEqual(result.get_best_model(), ("M_1111", 8.0))
