"""Regression checks for the file interface and scoring contract.

The inverse optimizer and equilibrium solver are mocked in these tests.
"""

import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from design.api import load_targets, replay, save_result, solve, validate_targets
from kugel_generator.forward import InfeasibleEquilibrium


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def target_data():
    """Small disjoint controls and three varying response columns."""
    return {
        "design_controls": [[3e-4, 0, 7000, 0]],
        "design_targets": [[0, -8e-6, 0.2]],
        "validation_controls": [[2.5e-4, -10, 7000, 0], [3.5e-4, 10, 7000, 0]],
        "validation_targets": [[-1e-6, -1e-5, 0.1], [1e-6, -6e-6, 0.3]],
    }


def exact_replay(model, grid, shape, controls, targets):
    """Deterministic perfect responses for interface checks."""
    return targets.copy(), {
        "physical_pass": len(controls),
        "total": len(controls),
        "failures": [],
        "rmse_si": [0.0, 0.0, 0.0],
        "max_absolute_error_si": [0.0, 0.0, 0.0],
    }


class TargetFileTests(unittest.TestCase):
    def test_json_and_npz_have_the_same_array_contract(self):
        with TemporaryDirectory() as directory:
            json_path = Path(directory) / "targets.json"
            npz_path = Path(directory) / "targets.npz"
            json_path.write_text(json.dumps(target_data()), encoding="utf-8")
            np.savez(npz_path, **target_data())
            json_data, npz_data = load_targets(json_path), load_targets(npz_path)
        for key in json_data:
            np.testing.assert_array_equal(json_data[key], npz_data[key])

    def test_malformed_json_schema_has_actionable_value_errors(self):
        for payload in ([], {}, {"design_controls": [[3e-4, 0, 7000, 0]]}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_targets(payload)

    def test_constant_targets_accept_explicit_physical_scales(self):
        data = target_data()
        data["validation_targets"] = [[0, 0, 0.2], [0, 0, 0.2]]
        with self.assertRaises(ValueError):
            validate_targets(data)
        data["response_scales_si"] = [1e-6, 2e-6, 0.1]
        checked = validate_targets(data)
        np.testing.assert_array_equal(checked["response_scales_si"], [1e-6, 2e-6, 0.1])

    def test_invalid_data_cannot_receive_finite_normalization(self):
        cases = []
        data = target_data()
        data["validation_targets"] = [[1e308]*3, [-1e308]*3]
        cases.append(data)
        data = target_data()
        data["response_scales_si"] = [1, 0, 1]
        cases.append(data)
        data = target_data()
        data["design_controls"][0][0] = 0
        cases.append(data)
        data = target_data()
        data["validation_controls"][0] = data["design_controls"][0]
        cases.append(data)
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_targets(data)

    def test_npz_object_arrays_cannot_load_pickle(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "object.npz"
            np.savez(path, **target_data(), unexpected=np.array([{"object": 1}], dtype=object))
            with self.assertRaises(ValueError):
                load_targets(path)


class ReconstructionContractTests(unittest.TestCase):
    def test_invalid_parameters_are_rejected_before_inverse_fit(self):
        invalid = (
            {"n": True}, {"n": 1.0}, {"n": 2},
            {"centers": True}, {"centers": 30.0}, {"centers": 1},
            {"rho": True}, {"rho": 0}, {"rho": float("nan")},
            {"maxiter": 0}, {"maxiter": 1.5}, {"maxiter": False},
        )
        defaults = {"n": 1, "kernel": "gaussian", "centers": 30, "rho": 0.75}
        with patch("design.api.fit_regularized") as inverse:
            for change in invalid:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    solve(target_data(), **(defaults | change))
            inverse.assert_not_called()

    def test_perfect_prediction_is_100_and_export_roundtrips(self):
        diagnostics = {"final_equation_loss": 0.0, "total_objective": 0.0}
        with patch("design.api.fit_regularized", return_value=(np.zeros(30), diagnostics)), \
                patch("design.api.replay", side_effect=exact_replay):
            summary, arrays = solve(target_data(), n=1, kernel="gaussian", centers=30, rho=0.75)
        self.assertEqual(summary["score"], 100)
        self.assertEqual(summary["joint_nrmse"], 0)
        self.assertEqual(summary["objective_mode"], "penalized")
        with TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            save_result(output, summary, arrays)
            saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["score"], 100)
            restored_targets = load_targets(output / "reconstruction.npz")
            for split in ("design", "validation"):
                for name in ("controls", "targets"):
                    key = f"{split}_{name}"
                    np.testing.assert_array_equal(restored_targets[key], arrays[key])
            with np.load(output / "reconstruction.npz", allow_pickle=False) as saved_arrays:
                self.assertEqual(saved_arrays["correction_m"].shape, (2049,))
                self.assertEqual(saved_arrays["coefficients_um"].shape, (30,))

    def test_replay_withholds_metrics_after_one_physical_failure(self):
        data = validate_targets(target_data())
        shape = np.zeros(5)
        first_state = SimpleNamespace(omega_rad_s=0.1)
        with patch("design.api.Forward") as forward:
            forward.return_value.equilibrium.side_effect = [
                (np.array([-1e-6, -1e-5]), first_state, 2),
                InfeasibleEquilibrium("No feasible equilibrium"),
            ]
            actual, report = replay("model", "grid", shape,
                                    data["validation_controls"], data["validation_targets"])
            forward.assert_called_once_with("model", "grid", shape)
        self.assertEqual(report["physical_pass"], 1)
        self.assertEqual(report["total"], 2)
        self.assertIsNone(report["rmse_si"])
        self.assertIsNone(report["max_absolute_error_si"])
        self.assertTrue(np.isnan(actual[1]).all())
        self.assertEqual(report["failures"][0]["row"], 1)

    def test_cli_invalid_input_exits_cleanly_without_creating_output(self):
        with TemporaryDirectory() as directory:
            targets = Path(directory) / "invalid.json"
            targets.write_text("{}", encoding="utf-8")
            output = Path(directory) / "result"
            process = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "main.py"), str(targets),
                 "--output", str(output)],
                capture_output=True, text=True, check=False, cwd=PROJECT_ROOT,
            )
            self.assertEqual(process.returncode, 2)
            self.assertIn("Missing target arrays", process.stderr)
            self.assertNotIn("Traceback", process.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
