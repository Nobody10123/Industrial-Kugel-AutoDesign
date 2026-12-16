"""Validated target files, inverse fitting, and fixed-shape forward checks."""

import json
from importlib.metadata import version
from dataclasses import asdict, replace
from functools import partial
from numbers import Integral, Real
from pathlib import Path
import platform

import numpy as np

from kugel_generator.forward import Forward, Grid, InfeasibleEquilibrium
from kugel_inverse.conditions import Model, width_rad
from kugel_inverse.kernels import KERNELS, kernel_matrix
from .reconstruction import DEFAULT_OPTIONS
from .regularized import fit_regularized

FIT_POINTS = 513
VERIFY_POINTS = 2049


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in ("numpy", "scipy", "threadpoolctl")}}


class Basis:
    """Uniform kernel centers with coefficients in micrometers."""

    def __init__(self, model, kernel, count, rho):
        positive_integer(count, "M")
        if kernel not in KERNELS or not 2 <= count < FIT_POINTS:
            raise ValueError("Choose a supported kernel and 2 <= M < 513.")
        if isinstance(rho, bool) or not isinstance(rho, Real) or not np.isfinite(rho) or rho <= 0:
            raise ValueError("rho must be positive and finite.")
        self.kernel = kernel
        self.centers = np.linspace(-model.phi_rad, model.phi_rad, count)
        self.width = width_rad(model, count, rho)

    def at(self, theta):
        return kernel_matrix(self.kernel, theta, self.centers, self.width)


def load_targets(path):
    """JSON and NPZ share named arrays in SI units. Pickle is disabled."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            data = dict(saved)
    else:
        raise ValueError("Target files must be .json or .npz.")
    return validate_targets(data)


def validate_targets(data):
    """Normalize arrays and reject malformed data before fitting."""
    if not isinstance(data, dict):
        raise ValueError("The target file must contain named arrays.")
    required = {f"{split}_{name}" for split in ("design", "validation")
                for name in ("controls", "targets")}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Missing target arrays: {', '.join(sorted(missing))}.")
    data = dict(data)
    for prefix in ("design", "validation"):
        try:
            controls = np.asarray(data[f"{prefix}_controls"], dtype=float)
            targets = np.asarray(data[f"{prefix}_targets"], dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{prefix} arrays must contain rectangular numeric rows.") from exc
        if controls.ndim != 2 or controls.shape[1] != 4 or not len(controls):
            raise ValueError(f"{prefix}_controls must have shape (rows, 4).")
        if targets.shape != (len(controls), 3):
            raise ValueError(f"{prefix}_targets must have shape (rows, 3).")
        if not np.isfinite(controls).all() or not np.isfinite(targets).all():
            raise ValueError("Controls and targets must be finite.")
        if np.any(controls[:, 0] <= 0):
            raise ValueError("Inlet flows must be positive.")
        data[f"{prefix}_controls"], data[f"{prefix}_targets"] = controls, targets
    if len(data["validation_targets"]) < 2:
        raise ValueError("Provide at least two validation rows.")
    constant = np.all(data["validation_targets"] == data["validation_targets"][0], axis=0)
    if "response_scales_si" not in data and np.any(constant):
        raise ValueError("Constant validation targets require explicit response_scales_si.")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scales = np.asarray(data.get("response_scales_si", data["validation_targets"].std(axis=0)), dtype=float)
    if scales.shape != (3,) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Provide positive finite response_scales_si=[x_m, z_m, omega_rad_s] "
                         "when a validation target column is constant.")
    data["response_scales_si"] = scales
    if set(map(tuple, data["design_controls"])) & set(map(tuple, data["validation_controls"])):
        raise ValueError("Design and validation controls must be disjoint.")
    return data


def replay(model, grid, shape, controls, targets):
    """Solve all requested equilibria and score only complete physical success."""
    forward = Forward(model, grid, shape)
    actual = np.full_like(targets, np.nan)
    failures = []
    for i, (flow, fx, fz, torque) in enumerate(controls):
        try:
            center, state, _ = forward.equilibrium(
                flow, (0., 0.), target_N=(fx, fz), applied_torque_Nm=torque
            )
            forward.quality(state, target_N=(fx, fz))
            response = np.array([*center, state.omega_rad_s])
            if not np.isfinite(response).all():
                raise InfeasibleEquilibrium("Nonfinite equilibrium response.")
            actual[i] = response
        except (InfeasibleEquilibrium, np.linalg.LinAlgError) as exc:
            failures.append({"row": i, "reason": str(exc)})
    report = {"physical_pass": len(controls) - len(failures), "total": len(controls),
              "failures": failures, "rmse_si": None, "max_absolute_error_si": None}
    if not failures:
        error = actual - targets
        with np.errstate(over="ignore", invalid="ignore"):
            rmse = np.sqrt(np.mean(error**2, axis=0))
        if not np.isfinite(rmse).all():
            raise ValueError("Response errors overflowed. Check target values and units.")
        report["rmse_si"] = rmse.tolist()
        report["max_absolute_error_si"] = np.abs(error).max(axis=0).tolist()
    return actual, report


def solve(data, *, n, kernel, centers, rho, maxiter=3000, regularization=1e-10,
          max_seconds=60, gtol=1e-9, inverse_runner=None):
    """Fit on the first N design rows, then freeze the shape for verification."""
    data = validate_targets(data)
    positive_integer(n, "N")
    if not 1 <= n <= len(data["design_controls"]):
        raise ValueError("N must be between 1 and the available design row count.")
    model = Model()
    positive_integer(maxiter, "maxiter")
    fit_grid, verify_grid = Grid(model, FIT_POINTS), Grid(model, VERIFY_POINTS)
    basis = Basis(model, kernel, centers, rho)
    options = replace(DEFAULT_OPTIONS, maxiter=maxiter)
    controls, targets = data["design_controls"][:n], data["design_targets"][:n]
    runner = (partial(fit_regularized, regularization=regularization,
                      max_seconds=max_seconds, gtol=gtol)
              if inverse_runner is None else inverse_runner)
    weights, diagnostics = runner(
        model, fit_grid, basis, controls, targets, np.zeros(FIT_POINTS), options
    )
    correction = 1e-6 * (basis.at(verify_grid.theta) @ weights)
    predictions, reports = {}, {}
    for split, u, y in (("design", controls, targets),
                        ("validation", data["validation_controls"], data["validation_targets"])):
        predictions[split], reports[split] = replay(model, verify_grid, correction, u, y)
    final_loss = diagnostics["final_equation_loss"]
    objective_ok = bool(np.isfinite(final_loss) and final_loss >= 0
                        and np.isfinite(diagnostics["total_objective"]))
    score, joint = None, None
    normalized = None
    scales = data["response_scales_si"]
    if objective_ok and all(r["physical_pass"] == r["total"] for r in reports.values()):
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = np.asarray(reports["validation"]["rmse_si"]) / scales
            joint = float(np.sqrt(np.mean(normalized**2)))
        if not np.isfinite(joint):
            raise ValueError("Normalized errors overflowed. Check response_scales_si.")
        score = 100 / (1 + joint)
    summary = {"N": n, "kernel": kernel, "M": centers, "rho": rho,
               "objective_mode": "penalized",
               "kernel_width_rad": basis.width, "score": score, "joint_nrmse": joint,
               "status": "ok" if score is not None else "unscored",
               "response_scales_si": scales.tolist(),
               "normalized_rmse": normalized.tolist() if normalized is not None else None,
               "grid_points": {"fit": FIT_POINTS, "verification": VERIFY_POINTS},
               "environment": environment(),
               "correction_range_um": [float(correction.min()*1e6), float(correction.max()*1e6)],
               "model": asdict(model), "fit": diagnostics, "forward": reports}
    arrays = {"theta_rad": verify_grid.theta, "correction_m": correction,
              "centers_rad": basis.centers, "coefficients_um": weights,
              "design_predictions": predictions["design"],
              "validation_predictions": predictions["validation"],
              "design_controls": controls, "design_targets": targets,
              "validation_controls": data["validation_controls"],
              "validation_targets": data["validation_targets"],
              "response_scales_si": scales}
    return summary, arrays


def save_result(output, summary, arrays):
    """A summary is written only after the numeric archive is complete."""
    output = Path(output)
    document = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "reconstruction.npz", **arrays)
    (output / "summary.json").write_text(document, encoding="utf-8")
