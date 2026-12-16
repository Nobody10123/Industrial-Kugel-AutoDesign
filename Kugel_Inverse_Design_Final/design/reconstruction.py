"""Build normalized physics residuals from prescribed operating responses."""

from dataclasses import dataclass

import numpy as np

from kugel_inverse.physics import JointObjective


@dataclass(frozen=True)
class SolverOptions:
    maxiter: int = 3000


DEFAULT_OPTIONS = SolverOptions()


def observation_rows(controls, targets):
    """Pack SI targets into the physical model's seven-column observation schema."""
    controls = np.asarray(controls, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if controls.ndim != 2 or controls.shape[1] != 4 or not len(controls):
        raise ValueError("Supply controls in (Q, Fx, Fz, T) order.")
    if targets.shape != (len(controls), 3):
        raise ValueError("Supply one target (x, z, omega) per control row.")
    if not np.isfinite(controls).all() or not np.isfinite(targets).all():
        raise ValueError("Controls and target responses must be finite.")
    if np.any(controls[:, 0] <= 0):
        raise ValueError("Inlet flows must be positive.")
    return np.column_stack((controls[:, 0], targets, controls[:, 1:]))


def prepare_problem(model, grid, basis, controls, targets, baseline_m):
    """Share one correction across all prescribed design conditions."""
    baseline_m = np.asarray(baseline_m, dtype=float)
    if baseline_m.shape != grid.theta.shape or not np.isfinite(baseline_m).all():
        raise ValueError("The fixed base must be finite at every fit-grid angle.")
    rows = observation_rows(controls, targets)
    problem = JointObjective(model, rows, len(basis.centers), len(grid.theta), basis.width, basis.kernel)
    if not (np.array_equal(problem.theta, grid.theta)
            and np.array_equal(problem.centers, basis.centers)):
        raise ValueError("Use the model's uniform angular grid and kernel centers.")
    problem.gap_base = problem.gap_base + baseline_m[None, :] / model.clearance_m
    problem.lowest_base_gap = problem.gap_base.min(axis=0)
    return problem
