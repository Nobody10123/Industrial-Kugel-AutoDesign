"""A known-feasible nonlinear response map along a continuous operating path."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from kugel_generator.forward import Forward, Grid, InfeasibleEquilibrium
from kugel_inverse.conditions import Model
from .api import Basis, VERIFY_POINTS, positive_integer, validate_targets


def operating_path(model, parameter):
    """Vary flow monotonically and loads and torque nonlinearly with t."""
    t = np.asarray(parameter, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.abs(t) > 1):
        raise ValueError("Operating parameters must be a finite vector in [-1, 1].")
    weight = model.target_Fz_N
    return np.column_stack((
        3e-4 * (1 + 0.2 * t),
        weight * (0.012 * t + 0.004 * np.sin(2 * np.pi * t)),
        weight * (1.10 + 0.035 * np.cos(np.pi * t)),
        0.001 * np.sin(np.pi * t) + 0.0005 * np.sin(3 * np.pi * t),
    ))


def reference_sleeve(model, grid):
    """A signed multi-lobe profile represented in the demonstration basis."""
    basis = Basis(model, "gaussian", 40, 1.0)
    s = basis.centers / model.phi_rad
    coefficients_um = (1 - s**2) * (
        8 * np.sin(2 * np.pi * s) + 5 * np.cos(3 * np.pi * s)
        + 3 * np.sin(5 * np.pi * s)
    )
    correction_m = 1e-6 * (basis.at(grid.theta) @ coefficients_um)
    return basis, coefficients_um, correction_m


def target_response(model, grid, correction_m, controls):
    """Define y*(u) by the fixed reference sleeve's forward equilibrium."""
    forward = Forward(model, grid, correction_m)
    targets = np.empty((len(controls), 3))
    for index, (flow, fx, fz, torque) in enumerate(controls):
        try:
            center, state, _ = forward.equilibrium(
                flow, (0., 0.), target_N=(fx, fz), applied_torque_Nm=torque
            )
            forward.quality(state, target_N=(fx, fz))
            targets[index] = (*center, state.omega_rad_s)
            if not np.isfinite(targets[index]).all():
                raise InfeasibleEquilibrium("Nonfinite response.")
        except (InfeasibleEquilibrium, np.linalg.LinAlgError) as exc:
            raise ValueError(f"Reference target failed physical checks at row {index}: {exc}") from exc
    return targets


def build_targets(*, design_count=15, validation_count=80, curve_count=201, seed=604515):
    """Sample design, random validation and display curves from the same map."""
    for name, value in (("design_count", design_count), ("validation_count", validation_count),
                        ("curve_count", curve_count)):
        positive_integer(value, name)
    if design_count < 2 or validation_count < 2 or curve_count < 3:
        raise ValueError("Use at least 2 design, 2 validation and 3 curve points.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    model = Model()
    grid = Grid(model, VERIFY_POINTS)
    basis, coefficients_um, correction_m = reference_sleeve(model, grid)
    rng = np.random.default_rng(seed)
    parameters = {
        "design": np.linspace(-1, 1, design_count),
        "validation": np.sort(rng.uniform(-1, 1, validation_count)),
        "curve": np.linspace(-1, 1, curve_count),
    }
    arrays = {}
    with threadpool_limits(1):
        for split, values in parameters.items():
            controls = operating_path(model, values)
            arrays[f"{split}_parameter"] = values
            arrays[f"{split}_controls"] = controls
            arrays[f"{split}_targets"] = target_response(model, grid, correction_m, controls)
    arrays = validate_targets(arrays)
    reference = {"theta_rad": grid.theta, "correction_m": correction_m,
                 "centers_rad": basis.centers, "coefficients_um": coefficients_um}
    metadata = {
        "name": "nonlinear_reference_sleeve",
        "target_definition": "y*(t) = Forward(g_reference, controls(t)); t in [-1, 1]",
        "parameter_from_flow": "t = (Q / (3e-4 m3/s) - 1) / 0.2",
        "control_formulas": {
            "Q_m3_s": "3e-4 * (1 + 0.2*t)",
            "Fx_N": "W * (0.012*t + 0.004*sin(2*pi*t))",
            "Fz_N": "W * (1.10 + 0.035*cos(pi*t))",
            "torque_Nm": "0.001*sin(pi*t) + 0.0005*sin(3*pi*t)",
            "W_N": model.target_Fz_N,
        },
        "reference_formula": (
            "g_ref(theta) = 1e-6 * sum_j alpha_j_um * k_gaussian(theta, c_j, ell); "
            "s_j=c_j/phi; alpha_j_um=(1-s_j^2)*(8*sin(2*pi*s_j)+5*cos(3*pi*s_j)"
            "+3*sin(5*pi*s_j)); ell=2*phi/(40-1)"
        ),
        "reference_kernel": "gaussian", "reference_M": 40, "reference_rho": 1.0,
        "reference_correction_range_um": [float(correction_m.min()*1e6), float(correction_m.max()*1e6)],
        "design_count": design_count, "validation_count": validation_count,
        "curve_count": curve_count, "validation_seed": int(seed),
        "target_grid_points": VERIFY_POINTS, "model": asdict(model),
        "inverse_inputs": "targets.npz contains only control/response samples, parameters and scoring scales.",
        "reference_storage": "reference_shape.npz is separate from inverse input.",
    }
    return arrays, reference, metadata


def save_targets(output, arrays, reference, metadata):
    """Keep reference geometry outside the inverse input archive."""
    output = Path(output)
    document = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "targets.npz", **arrays)
    np.savez_compressed(output / "reference_shape.npz", **reference)
    (output / "scenario.json").write_text(document, encoding="utf-8")
