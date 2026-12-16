"""One-stage objective algebra and budget semantics on a small quadratic model."""

from dataclasses import replace
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from design.reconstruction import DEFAULT_OPTIONS
from design.regularized import RegularizedObjective, fit_regularized
from kugel_inverse.physics import Evaluation


class QuadraticPhysics:
    def __init__(self):
        self.target = np.zeros((2, 3))
        self.kernel = np.array([[2.0, 0.2], [0.2, 1.0]])
        self.basis = np.eye(2)
        self.lowest_base_gap = np.full(2, 10.0)
        self.gap_floor = 0.0
        self.matrix = np.array([[1., 2.], [0.5, -1.], [1.5, 0.3],
                                [-0.2, 0.7], [0.8, 1.1], [-1., 0.4]])
        self.response = np.array([0.3, -0.1, 0.2, 0.6, 0.1, -0.2])
        self.calls = 0

    def initial_coefficients(self):
        return np.zeros(2)

    def evaluate(self, coefficients, profile=None, full_jacobian=False, *, max_data_loss=np.inf):
        self.calls += 1
        residual = self.matrix @ coefficients - self.response
        loss = float(residual @ residual / (2 * len(self.target)))
        if loss > max_data_loss:
            return None
        return Evaluation(
            data_loss=loss, gradient=self.matrix.T @ residual / len(self.target),
            normalized_residual=residual.reshape(2, 3), left_fraction=np.full(2, 0.5),
            min_interior_pressure_Pa=np.ones((2, 2)), active_normals=np.empty((0, 2)),
            jacobian=self.matrix.copy() if full_jacobian else None,
        )


class RegularizedObjectiveTests(unittest.TestCase):
    def test_total_value_and_analytic_gradient_match_finite_differences(self):
        physics = QuadraticPhysics()
        objective = RegularizedObjective(physics, 0.7)
        alpha = np.array([0.2, -0.1])
        state = objective.evaluate(alpha)
        expected_half_norm = 0.5 * alpha @ physics.kernel @ alpha
        expected_physics = physics.evaluate(alpha).data_loss
        self.assertAlmostEqual(state.data_loss, expected_physics + 0.7 * expected_half_norm)
        self.assertAlmostEqual(state.physics_loss, expected_physics)
        numerical = np.zeros(2)
        for i in range(2):
            direction = np.eye(2)[i] * 1e-6
            numerical[i] = (objective.evaluate(alpha + direction).data_loss
                            - objective.evaluate(alpha - direction).data_loss) / 2e-6
        np.testing.assert_allclose(state.gradient, numerical, rtol=1e-8, atol=1e-10)

    def test_stacked_jacobian_has_exact_regularized_gauss_newton_curvature(self):
        physics = QuadraticPhysics()
        objective = RegularizedObjective(physics, 0.3)
        state = objective.evaluate(np.array([0.1, 0.2]), full_jacobian=True)
        n = len(physics.target)
        expected = physics.matrix.T @ physics.matrix / n + 0.3 * physics.kernel
        np.testing.assert_allclose(state.jacobian.T @ state.jacobian / n, expected, atol=1e-14)
        self.assertEqual(len(objective.target), 2)
        self.assertEqual(state.jacobian.shape, (8, 2))
        np.testing.assert_array_equal(state.active_normals, np.empty((0, 2)))

    def test_trial_filter_applies_to_total_objective(self):
        physics = QuadraticPhysics()
        objective = RegularizedObjective(physics, 2.0)
        alpha = np.array([0.5, 0.1])
        state = objective.evaluate(alpha)
        self.assertIsNone(objective.evaluate(alpha, max_data_loss=state.data_loss - 1e-5))
        self.assertIsNotNone(objective.evaluate(alpha, max_data_loss=state.data_loss + 1e-5))
        calls = physics.calls
        self.assertIsNone(objective.evaluate(alpha, max_data_loss=0))
        self.assertEqual(physics.calls, calls)

    def test_invalid_regularization_and_budget_are_rejected(self):
        for value in (-1., np.nan, np.inf, True):
            with self.subTest(regularization=value), self.assertRaises(ValueError):
                RegularizedObjective(QuadraticPhysics(), value)
        for value in (0., -1., np.nan, np.inf, True):
            with self.subTest(budget=value), patch("design.regularized.prepare_problem") as prepare:
                with self.assertRaises(ValueError):
                    fit_regularized(None, None, None, None, None, None, max_seconds=value)
                prepare.assert_not_called()

    def test_budget_expiry_preserves_feasible_state_without_claiming_convergence(self):
        physics = QuadraticPhysics()
        clock = count(1.0, 1.0)
        with patch("design.regularized.prepare_problem", return_value=physics), \
                patch("design.regularized.perf_counter", side_effect=lambda: next(clock)), \
                patch("builtins.print"):
            weights, diagnostics = fit_regularized(
                SimpleNamespace(clearance_m=1e-6), None, None, None, None, None,
                options=replace(DEFAULT_OPTIONS, maxiter=2), regularization=0.1, max_seconds=0.1,
            )
        np.testing.assert_array_equal(weights, np.zeros(2))
        self.assertEqual(diagnostics["status"], "time_limit")
        self.assertFalse(diagnostics["converged"])
        self.assertEqual(diagnostics["objective_mode"], "penalized")
        self.assertIsNone(diagnostics["equation_loss_cap"])
        self.assertTrue(np.isfinite(diagnostics["total_objective"]))
        self.assertGreater(diagnostics["projected_gradient"], diagnostics["gtol"])

    def test_quadratic_fit_matches_closed_form_regularized_solution(self):
        physics = QuadraticPhysics()
        weight = 0.4
        expected = np.linalg.solve(
            physics.matrix.T @ physics.matrix / len(physics.target) + weight * physics.kernel,
            physics.matrix.T @ physics.response / len(physics.target),
        )
        with patch("design.regularized.prepare_problem", return_value=physics), patch("builtins.print"):
            weights, diagnostics = fit_regularized(
                SimpleNamespace(clearance_m=1e-6), None, None, None, None, None,
                options=replace(DEFAULT_OPTIONS, maxiter=100), regularization=weight, gtol=1e-10,
            )
        np.testing.assert_allclose(weights, expected, atol=1e-9)
        self.assertTrue(diagnostics["converged"])
        self.assertLessEqual(diagnostics["projected_gradient"], 1e-10)

    def test_iteration_guard_limits_total_accepted_steps(self):
        with patch("design.regularized.prepare_problem", return_value=QuadraticPhysics()), \
                patch("builtins.print"):
            _, diagnostics = fit_regularized(
                SimpleNamespace(clearance_m=1e-6), None, None, None, None, None,
                options=replace(DEFAULT_OPTIONS, maxiter=1), regularization=0.4, gtol=1e-30,
            )
        self.assertEqual(diagnostics["status"], "iteration_limit")
        self.assertEqual(diagnostics["iterations"], 1)
        self.assertFalse(diagnostics["converged"])


if __name__ == "__main__":
    unittest.main()
