"""Validation-only regularization selection and independent test replay."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from design.selection import split_heldout, tune_regularization


def target_data(count=80):
    """Distinct held-out controls with varying response scales."""
    t = np.linspace(-1.0, 1.0, count)
    return {
        "design_controls": np.array([[4e-4, 0, 7000, 0]]),
        "design_targets": np.array([[0, -8e-6, 0.2]]),
        "validation_controls": np.column_stack((
            3e-4 + 5e-5*t, 20*t, np.full(count, 7000.0), np.zeros(count),
        )),
        "validation_targets": np.column_stack((1e-6*t, 2e-6*t**2, 0.2 + 0.1*t**3)),
        "response_scales_si": np.array([99.0, 99.0, 99.0]),
    }


class HeldOutSplitTests(unittest.TestCase):
    def test_split_is_reproducible_disjoint_and_uses_only_validation_scales(self):
        original = target_data()
        selected, testing, metadata = split_heldout(original, seed=1337)
        again, test_again, repeated = split_heldout(original, seed=1337)
        self.assertEqual(metadata, repeated)
        self.assertEqual(metadata["validation_count"], 40)
        self.assertEqual(metadata["test_count"], 40)
        self.assertEqual(metadata["scale_source"], "validation_std")
        self.assertEqual(set(metadata["validation_indices"]) & set(metadata["test_indices"]), set())
        self.assertEqual(set(metadata["validation_indices"]) | set(metadata["test_indices"]), set(range(80)))
        np.testing.assert_array_equal(selected["validation_controls"], again["validation_controls"])
        np.testing.assert_array_equal(testing["controls"], test_again["controls"])
        np.testing.assert_allclose(
            selected["response_scales_si"], selected["validation_targets"].std(axis=0),
        )
        self.assertFalse(np.array_equal(selected["response_scales_si"], original["response_scales_si"]))
        np.testing.assert_array_equal(original["response_scales_si"], [99.0, 99.0, 99.0])

        # Alter only test responses. Selection scales must be unchanged.
        altered = target_data()
        altered["validation_targets"][metadata["test_indices"]] *= 1000
        changed, _, _ = split_heldout(altered, seed=1337)
        np.testing.assert_array_equal(selected["response_scales_si"], changed["response_scales_si"])

    def test_constant_targets_accept_explicit_fixed_scales(self):
        data = target_data(8)
        data["validation_targets"] = np.tile([1e-6, -1e-6, 0.2], (8, 1))
        with self.assertRaisesRegex(ValueError, "Constant validation targets"):
            split_heldout(data)
        selected, _, metadata = split_heldout(data, response_scales=[1e-6, 2e-6, 0.1])
        np.testing.assert_array_equal(selected["response_scales_si"], [1e-6, 2e-6, 0.1])
        self.assertEqual(metadata["scale_source"], "explicit")

    def test_repeated_controls_cannot_cross_validation_and_test(self):
        data = target_data(8)
        order = np.random.default_rng(1337).permutation(8)
        data["validation_controls"][order[4]] = data["validation_controls"][order[0]]
        with self.assertRaisesRegex(ValueError, "Repeated held-out control"):
            split_heldout(data, seed=1337)


def fake_result(regularization, error, *, converged=True, physical=True):
    report = {"physical_pass": 4 if physical else 3, "total": 4, "failures": [],
              "rmse_si": [1e-8, 2e-8, 1e-3] if physical else None}
    summary = {
        "score": 100/(1+error) if physical else None,
        "joint_nrmse": error if physical else None,
        "forward": {"validation": report},
        "fit": {"converged": converged,
                "status": "gradient_converged" if converged else "time_limit",
                "final_equation_loss": 1e-8,
                "half_rkhs_norm_squared": 0.01,
                "total_objective": 1e-8 + regularization*0.01,
                "projected_gradient": 1e-10 if converged else 1e-4},
    }
    return summary, {"correction_m": np.full(2049, regularization)}


class RegularizationSelectionTests(unittest.TestCase):
    def test_validation_winner_is_fixed_before_the_single_test_replay(self):
        events = []
        source = target_data(8)
        selected, test_data, _ = split_heldout(source)

        def inverse(data, *, inverse_runner, **kwargs):
            regularization = inverse_runner.keywords["regularization"]
            events.append(("fit", regularization))
            np.testing.assert_array_equal(data["validation_controls"], selected["validation_controls"])
            self.assertEqual(set(map(tuple, data["validation_controls"])) &
                             set(map(tuple, test_data["controls"])), set())
            if regularization == 1e-6:
                raise ValueError("Rejected geometry")
            if regularization == 1e-5:
                return fake_result(regularization, 0.0001, converged=False)
            if regularization == 1e-2:
                return fake_result(regularization, 0.00001, physical=False)
            return fake_result(regularization, 0.01 if regularization == 1e-4 else 0.02)

        def test_replay(model, grid, shape, controls, targets):
            self.assertEqual(len([event for event in events if event[0] == "fit"]), 5)
            events.append(("test", float(shape[0])))
            np.testing.assert_array_equal(controls, test_data["controls"])
            np.testing.assert_array_equal(targets, test_data["targets"])
            np.testing.assert_array_equal(shape, np.full(2049, 1e-4))
            return targets.copy(), {"physical_pass": 4, "total": 4, "failures": [],
                                    "rmse_si": [1.0, 2.0, 3.0]}

        with TemporaryDirectory() as temp, \
                patch("design.selection.solve", side_effect=inverse) as inverse_mock, \
                patch("design.selection.replay", side_effect=test_replay) as replay_mock, \
                patch("design.selection.save_result") as export:
            output = Path(temp) / "selection"
            result = tune_regularization(
                source, n=1, centers=30, kernel="gaussian", rho=0.75,
                lambdas=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6], directory=output,
            )
            with (output / "lambda_candidates.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            saved = json.loads((output / "selection.json").read_text(encoding="utf-8"))
            self.assertEqual(result["lambda"], 1e-4)
            self.assertEqual(saved["lambda"], 1e-4)
            self.assertEqual(result["validation_nrmse"], 0.01)
            self.assertGreater(result["test_nrmse"], result["validation_nrmse"])
            self.assertEqual(inverse_mock.call_count, 5)
            replay_mock.assert_called_once()
            self.assertEqual(events[-1], ("test", 1e-4))
            self.assertEqual([float(row["lambda"]) for row in rows], sorted([1e-2, 1e-3, 1e-4, 1e-5, 1e-6]))
            self.assertEqual([float(row["lambda"]) for row in rows if row["eligible"] == "True"], [1e-4, 1e-3])
            self.assertIn("Rejected geometry", rows[0]["error"])
            self.assertEqual(export.call_args.args[0], output / "best")
            self.assertIn("test_predictions", export.call_args.args[2])

    def test_no_converged_candidate_leaves_test_responses_unused(self):
        with TemporaryDirectory() as temp, \
                patch("design.selection.solve", return_value=fake_result(1e-4, 0.001, converged=False)), \
                patch("design.selection.replay") as replay_mock, \
                patch("design.selection.save_result"):
            output = Path(temp) / "selection"
            result = tune_regularization(
                target_data(8), n=1, centers=30, kernel="gaussian", rho=0.75,
                lambdas=[1e-4], directory=output,
            )
            self.assertEqual(result["status"], "no_converged_candidate")
            self.assertFalse((output / "best").exists())
            replay_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
