"""Check saved demo arrays, reported errors, and numerical regression bounds."""

import argparse
import json
from pathlib import Path

import numpy as np

from kugel_inverse.kernels import kernel_matrix


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULT = PROJECT_ROOT / "examples" / "regularized15" / "best"
REGRESSION_RMSE_SI = np.array([5e-9, 1e-9, 1e-4])
REGRESSION_NRMSE = 1e-3


def _close(actual, expected, label, *, rtol=1e-6, atol=1e-15):
    """Compare numerical records with roundoff allowance."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if (actual.shape != expected.shape or not np.isfinite(expected).all()
            or not np.allclose(actual, expected, rtol=rtol, atol=atol)):
        raise ValueError(f"{label} disagrees with the saved numerical arrays.")


def verify_result(directory, *, require_test=False):
    """Check export consistency and the documented nonlinear demo error bounds.

    This reads stored predictions. It does not rerun optimization or certify
    their physical checks independently of the solver's exported report.
    """
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("The summary must be a JSON object.")
    required = {
        "theta_rad", "correction_m", "centers_rad", "coefficients_um", "response_scales_si",
        "design_controls", "design_targets", "design_predictions",
        "validation_controls", "validation_targets", "validation_predictions",
    }
    test_keys = {"test_controls", "test_targets", "test_predictions"}
    with np.load(directory / "reconstruction.npz", allow_pickle=False) as saved:
        missing = required - set(saved.files)
        if missing:
            raise ValueError(f"Missing result arrays {', '.join(sorted(missing))}.")
        present_test = test_keys & set(saved.files)
        if present_test and present_test != test_keys:
            raise ValueError("The result must include all three test arrays together.")
        if require_test and not present_test:
            raise ValueError("The reference result must include reserved test predictions.")
        keys = required | present_test
        arrays = {key: np.asarray(saved[key], dtype=float) for key in keys}
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("The verified result must contain finite arrays.")

    fit = summary["fit"]
    if summary["status"] != "ok" or fit.get("converged") is not True:
        raise ValueError("The demo must have a scored, converged reconstruction.")
    if fit["status"] not in ("gradient_converged", "constraint_converged"):
        raise ValueError("The solver termination state does not indicate convergence.")
    gradient, gtol = float(fit["projected_gradient"]), float(fit["gtol"])
    if not np.isfinite([gradient, gtol]).all() or not 0 <= gradient <= gtol or gtol <= 0:
        raise ValueError("The recorded projected gradient fails its stopping tolerance.")
    regularization = float(fit["regularization"])
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("The demo regularization weight must be finite and positive.")

    # The shape must reconstruct from its exported kernel coefficients.
    theta, correction = arrays["theta_rad"], arrays["correction_m"]
    centers, weights = arrays["centers_rad"], arrays["coefficients_um"]
    if (theta.ndim != 1 or len(theta) < 2 or correction.shape != theta.shape
            or centers.ndim != 1 or weights.shape != centers.shape):
        raise ValueError("Shape coordinates and coefficient arrays have inconsistent dimensions.")
    if len(centers) != summary["M"] or len(theta) != summary["grid_points"]["verification"]:
        raise ValueError("Shape dimensions disagree with the summary.")
    width = float(summary["kernel_width_rad"])
    if not np.isfinite(width) or width <= 0:
        raise ValueError("The saved kernel width must be finite and positive.")
    reconstructed = 1e-6 * (kernel_matrix(summary["kernel"], theta, centers, width) @ weights)
    _close(correction, reconstructed, "Surface correction", rtol=1e-9)
    alpha = weights / (float(summary["model"]["clearance_m"]) * 1e6)
    gram = kernel_matrix(summary["kernel"], centers, centers, width)
    half_norm = float(0.5 * alpha @ gram @ alpha)
    _close(half_norm, fit["half_rkhs_norm_squared"], "RKHS norm", rtol=1e-8)
    _close(regularization * half_norm, fit["regularization_loss"], "Weighted regularization")
    physics_loss = float(fit["final_equation_loss"])
    if not np.isfinite(physics_loss) or physics_loss < 0:
        raise ValueError("The physics loss must be finite and nonnegative.")
    _close(physics_loss + regularization * half_norm, fit["total_objective"], "Total objective")

    scales = arrays["response_scales_si"]
    if scales.shape != (3,) or np.any(scales <= 0):
        raise ValueError("Response scales must be a positive vector of length three.")
    _close(scales, summary["response_scales_si"], "Response normalization", rtol=1e-12, atol=0)
    results, counts = {}, {}
    splits = ("design", "validation", "test") if present_test else ("design", "validation")
    control_sets = []
    for split in splits:
        controls = arrays[f"{split}_controls"]
        targets = arrays[f"{split}_targets"]
        predictions = arrays[f"{split}_predictions"]
        if (targets.ndim != 2 or targets.shape[1] != 3 or not len(targets)
                or predictions.shape != targets.shape or controls.shape != (len(targets), 4)):
            raise ValueError(f"{split} controls, targets and predictions have incompatible shapes.")
        if np.any(controls[:, 0] <= 0):
            raise ValueError(f"{split} inlet flows must be positive.")
        controls_set = set(map(tuple, controls))
        if any(controls_set & earlier for earlier in control_sets):
            raise ValueError("Design, validation and test controls must be disjoint.")
        control_sets.append(controls_set)
        report = summary["forward"][split]
        count = len(targets)
        if report["total"] != count or report["physical_pass"] != count or report["failures"]:
            raise ValueError(f"Every {split} response must pass the recorded physical checks.")
        error = predictions - targets
        rmse = np.sqrt(np.mean(error**2, axis=0))
        max_abs = np.abs(error).max(axis=0)
        _close(rmse, report["rmse_si"], f"{split} RMSE")
        _close(max_abs, report["max_absolute_error_si"], f"{split} maximum error")
        if np.any(rmse > REGRESSION_RMSE_SI):
            raise ValueError(f"{split} errors exceed the demo regression bounds.")
        joint = float(np.sqrt(np.mean((rmse / scales)**2)))
        if not np.isfinite(joint) or joint >= REGRESSION_NRMSE:
            raise ValueError(f"{split} normalized error exceeds the demo regression bound.")
        results[split] = {"rmse_si": rmse.tolist(), "joint_nrmse": joint}
        counts[split] = count
    if counts["design"] != summary["N"]:
        raise ValueError("N disagrees with the exported design row count.")
    for split, error_key, score_key in (("validation", "joint_nrmse", "score"),
                                        ("test", "test_joint_nrmse", "test_score")):
        if split in results:
            joint = results[split]["joint_nrmse"]
            _close(joint, summary[error_key], f"{split} normalized error")
            _close(100 / (1 + joint), summary[score_key], f"{split} score")
    return {"status": "verified", "counts": counts, "errors": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, help="Defaults to the bundled selected result.")
    args = parser.parse_args()
    try:
        result = verify_result(args.result or DEFAULT_RESULT, require_test=args.result is None)
        if args.result is None and result["counts"] != {"design": 15, "validation": 40, "test": 40}:
            raise ValueError("The bundled example must contain 15 design, 40 validation and 40 test rows.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
