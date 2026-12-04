"""Check criterion scoring and shared fits in the synthetic benchmark."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from benchmark import DESIGNS, METHODS_BY_NAME, Fit, Search, generate_data, run_case, tolerance
from modelSelector.criterion import AIC, AIC_c, BIC, Mallows_Cp
from modelSelector.model import LinearRegressionModel


class SyntheticSearchBenchmarkTests(unittest.TestCase):
    def test_exact_ties_keep_the_first_best_model(self):
        calibrations = MagicMock(p=3, full=0b111, penalties=[(0, 2, 4, 6)])
        scores = {0b111: 12.0, 0b110: 10.0, 0b101: 10.0, 0b001: 10.0, 0b010: 9.0}
        calibrations.__getitem__.side_effect = lambda mask: Fit((scores[mask],), ())
        search = Search(calibrations, METHODS_BY_NAME["B-reverse"], 0)
        search.fit(0b111, "initial")
        search.fit(0b110, "backward")
        search.fit(0b101, "backward")
        search.fit(0b001, "forward_search")
        self.assertEqual((search.best, search.best_score), (0b110, 10.0))
        search.fit(0b010, "forward_search")
        self.assertEqual((search.best, search.best_score), (0b010, 9.0))

    def test_pairwise_predictors_are_distinct_sums_and_rank_deficient(self):
        for width in (4, 5, 6, 8, 16, 32):
            with self.subTest(width=width):
                case = dict(design="pairwise-sums", features=width, support=2, snr=5, observations=100,
                            seed=2024, replicate=0)
                x, _, _ = generate_data(case)
                gram = x.T @ x / case["observations"]
                np.testing.assert_allclose(np.diag(gram), 2)
                self.assertLess(float(np.max(gram - 2 * np.eye(width))), 1.5)
                self.assertLess(np.linalg.matrix_rank(x), width)

    def test_all_criteria_match_exhaustive_scores_on_the_same_fits(self):
        names = ("B-off", "B-reverse", "N-reverse")
        methods = [METHODS_BY_NAME[name] for name in names]
        original_fit = LinearRegressionModel.fit
        for design in DESIGNS:
            with self.subTest(design=design):
                case = dict(index=0, design=design, features=5, support=4, snr=5, observations=100,
                            seed=2024, replicate=0, verify=True, saliency="hessian")
                x, y, _ = generate_data(case)
                models = [LinearRegressionModel(f"M_{mask:05b}") for mask in range(32)]
                for model in models:
                    model.fit(data_x=x, data_y=y)
                criteria = {"AICc": AIC_c(), "AIC": AIC(), "BIC": BIC(), "Cp": Mallows_Cp(models[-1])}
                expected = {name: min(criterion(model) for model in models)
                            for name, criterion in criteria.items()}

                with patch.object(LinearRegressionModel, "fit", autospec=True, side_effect=original_fit) as fit:
                    result = run_case(case, methods)
                calls = fit.call_args_list
                self.assertCountEqual([call.args[0].id for call in calls], [model.id for model in models])
                self.assertTrue(all(call.kwargs["data_x"] is calls[0].kwargs["data_x"] and
                                    call.kwargs["data_y"] is calls[0].kwargs["data_y"] for call in calls))
                self.assertCountEqual([(row["criterion"], row["method"]) for row in result["results"]],
                                      [(criterion, method) for criterion in criteria for method in names])
                for row in result["results"]:
                    best = expected[row["criterion"]]
                    self.assertAlmostEqual(row["best_score"], best, delta=tolerance(best))
