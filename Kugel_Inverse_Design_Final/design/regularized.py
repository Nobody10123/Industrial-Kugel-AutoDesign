"""Single-stage physics fitting with a weighted RKHS quadratic penalty."""

import csv
from dataclasses import dataclass
import json
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np

from kugel_inverse.optimizer import physical_normals, physics_steps, projected_descent
from kugel_inverse.physics import Evaluation, InfeasibleGeometry
from .reconstruction import DEFAULT_OPTIONS, prepare_problem

CONVERGED_STATUSES = ("gradient_converged", "constraint_converged")


@dataclass
class RegularizedEvaluation(Evaluation):
    physics_loss: float = 0.0


class RegularizedObjective:
    """Reuse physical feasibility checks and add an exact quadratic residual block."""

    def __init__(self, problem, regularization):
        if (isinstance(regularization, bool) or not isinstance(regularization, Real)
                or not np.isfinite(regularization) or regularization < 0):
            raise ValueError("regularization must be finite and nonnegative.")
        self.problem = problem
        self.regularization = float(regularization)
        try:
            self.factor = np.linalg.cholesky(problem.kernel).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("The kernel Gram matrix must be positive definite.") from exc

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def half_norm(self, coefficients):
        field = self.factor @ coefficients
        return float(0.5 * (field @ field))

    def evaluate(self, coefficients, profile=None, full_jacobian=False, *, max_data_loss=np.inf):
        half_norm = self.half_norm(coefficients)
        weighted = self.regularization * half_norm
        if not np.isfinite(weighted):
            raise FloatingPointError("The weighted RKHS penalty is nonfinite.")
        remaining = max_data_loss - weighted
        if remaining < 0:
            return None
        state = self.problem.evaluate(
            coefficients, profile, full_jacobian, max_data_loss=remaining
        )
        if state is None:
            return None
        total = state.data_loss + weighted
        if not np.isfinite(total):
            raise FloatingPointError("The regularized objective is nonfinite.")
        if total > max_data_loss:
            return None
        jacobian = state.jacobian
        if full_jacobian:
            # physics_steps normalizes its Jacobian by sqrt(N).
            penalty_block = np.sqrt(len(self.problem.target)) * np.sqrt(self.regularization) * self.factor
            jacobian = np.vstack((jacobian, penalty_block))
        gradient = state.gradient + self.regularization * (self.factor.T @ (self.factor @ coefficients))
        return RegularizedEvaluation(
            **{**vars(state), "data_loss": total, "gradient": gradient, "jacobian": jacobian},
            physics_loss=state.data_loss,
        )


def projected_gradient(problem, coefficients, state):
    """Use the same column scaling and feasible-cone projection as the solver."""
    jacobian = state.jacobian / np.sqrt(len(problem.target))
    columns = np.linalg.norm(jacobian, axis=0)
    scale = np.maximum(columns, max(1e-12, 1e-3 * float(columns.max())))
    gradient = state.gradient / scale
    normals = physical_normals(problem, problem.basis @ coefficients, state)
    direction = projected_descent(gradient, normals, np.diag(1 / scale)) if len(normals) else -gradient
    return float(np.linalg.norm(direction, ord=np.inf))


class _BudgetExpired(Exception):
    pass


def fit_regularized(model, grid, basis, controls, targets, baseline_m, options=None, *,
                    regularization=1e-10, max_seconds=60, gtol=1e-9, directory=None):
    """Run Gauss-Newton until stationarity, an iteration limit or the time budget."""
    for name, value in (("max_seconds", max_seconds), ("gtol", gtol)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    options = DEFAULT_OPTIONS if options is None else options
    if isinstance(options.maxiter, bool) or not isinstance(options.maxiter, (int, np.integer)) or options.maxiter < 1:
        raise ValueError("maxiter must be a positive integer.")
    problem = RegularizedObjective(
        prepare_problem(model, grid, basis, controls, targets, baseline_m), regularization
    )
    started = perf_counter()
    output = Path(directory) if directory is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    evaluations = iterations = 0
    best_coefficients = best_state = None
    history, blocks = [], []
    initial_loss = None
    status = "time_limit"
    next_report = 0.0

    def consider(coefficients, state):
        nonlocal best_coefficients, best_state, initial_loss, iterations
        if state is None:
            return
        if initial_loss is None:
            initial_loss = state.physics_loss
        if best_state is not None and state.data_loss >= best_state.data_loss:
            return
        if best_state is not None:
            # Each lower-total trial has already passed the Armijo loss filter.
            iterations += 1
        best_coefficients = coefficients.copy()
        best_state = state
        history.append({
            "evaluations": evaluations, "total_objective": float(state.data_loss),
            "physics_loss": float(state.physics_loss), "half_rkhs_norm_squared": problem.half_norm(coefficients),
        })

    def report(force=False):
        nonlocal next_report
        elapsed = perf_counter() - started
        if best_state is None or (not force and elapsed < next_report):
            return
        next_report = elapsed + 5
        row = {"seconds": elapsed, "regularization": float(regularization),
               "evaluations": evaluations, "iterations": iterations,
               "total_objective": float(best_state.data_loss),
               "physics_loss": float(best_state.physics_loss),
               "half_rkhs_norm_squared": problem.half_norm(best_coefficients)}
        print(f"joint | lambda={regularization:g} | {elapsed:.1f}/{max_seconds:g} s"
              f" | evaluations={evaluations} | physics={best_state.physics_loss:.3e}"
              f" | weighted RKHS={regularization * problem.half_norm(best_coefficients):.3e}"
              f" | total={best_state.data_loss:.3e}", flush=True)
        if output is not None:
            path = output / "progress.csv"
            exists = path.exists()
            with path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
            temporary = output / "checkpoint.npz.tmp"
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, coefficients_normalized=best_coefficients)
            temporary.replace(output / "checkpoint.npz")
            (output / "checkpoint.json").write_text(
                json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

    def drive(steps):
        nonlocal evaluations
        try:
            request = next(steps)
            while True:
                report()
                if best_state is not None and perf_counter() - started >= max_seconds:
                    raise _BudgetExpired
                try:
                    state = problem.evaluate(
                        request.coefficients, request.profile, request.full_jacobian,
                        max_data_loss=request.max_data_loss,
                    )
                except InfeasibleGeometry:
                    state = None
                evaluations += 1
                consider(request.coefficients, state)
                try:
                    request = steps.send(state)
                except StopIteration as done:
                    return done.value
        finally:
            steps.close()

    start = problem.initial_coefficients()
    try:
        fit = drive(physics_steps(problem, start, options.maxiter, gtol))
        blocks.append({"status": fit.status, "iterations": fit.iterations,
                       "projected_gradient": float(fit.gradient_norm)})
        status = fit.status
        if fit.status in CONVERGED_STATUSES:
            # The reported stationarity belongs to the solver's endpoint.
            best_coefficients = fit.coefficients.copy()
            best_state = fit.evaluation
    except _BudgetExpired:
        status = "time_limit"

    if best_state is None:
        raise ValueError("No feasible initial state was found.")
    certificate_error = None
    try:
        checked = problem.evaluate(best_coefficients, full_jacobian=True)
        evaluations += 1
        stationarity = projected_gradient(problem, best_coefficients, checked)
        best_state = checked
    except (InfeasibleGeometry, FloatingPointError, np.linalg.LinAlgError) as exc:
        stationarity = None
        certificate_error = str(exc)
    converged = status in CONVERGED_STATUSES and stationarity is not None and stationarity <= gtol
    if status in CONVERGED_STATUSES and not converged:
        status = "stationarity_not_verified"
    half_norm = problem.half_norm(best_coefficients)
    report(force=True)
    unit_scale = model.clearance_m * 1e6
    diagnostics = {
        "solver": "regularized_gauss_newton", "objective_mode": "penalized",
        "regularization": float(regularization), "status": status, "converged": bool(converged),
        "initial_equation_loss": float(initial_loss),
        "final_equation_loss": float(best_state.physics_loss), "equation_loss_cap": None,
        "half_rkhs_norm_squared": half_norm,
        "regularization_loss": float(regularization * half_norm),
        "total_objective": float(best_state.data_loss),
        "rkhs_norm_um": float(np.sqrt(2 * half_norm) * unit_scale),
        "projected_gradient": stationarity, "certificate_error": certificate_error,
        "iterations": iterations, "equation_evaluations": evaluations,
        "elapsed_seconds": perf_counter() - started, "budget_seconds": float(max_seconds),
        "gtol": float(gtol), "maxiter": int(options.maxiter),
        "blocks": blocks, "objective_history": history,
    }
    return best_coefficients * unit_scale, diagnostics
