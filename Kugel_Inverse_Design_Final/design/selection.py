"""Select regularization using validation responses, then test the fixed winner."""

from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from kugel_generator.forward import Grid
from kugel_inverse.conditions import Model
from .api import Basis, VERIFY_POINTS, environment, positive_integer, replay, save_result, solve, validate_targets
from .regularized import fit_regularized
from .tables import write_table

FIELDS = (
    "candidate", "lambda", "eligible", "converged", "solver_status", "seconds",
    "physics_loss", "half_rkhs_norm_squared", "total_objective", "projected_gradient",
    "validation_nrmse", "validation_score", "validation_rmse_x_m",
    "validation_rmse_z_m", "validation_rmse_omega_rad_s", "error",
)


def split_heldout(data, *, validation_fraction=0.5, seed=604516, response_scales=None):
    """Use validation statistics only, with reproducible disjoint test indices."""
    if not np.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between zero and one.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("The split seed must be a nonnegative integer.")
    data = validate_targets(data)
    count = len(data["validation_controls"])
    validation_count = int(count * validation_fraction)
    if min(validation_count, count - validation_count) < 2:
        raise ValueError("The held-out pool must allow at least two validation and two test rows.")
    order = np.random.default_rng(seed).permutation(count)
    val_indices = np.sort(order[:validation_count])
    test_indices = np.sort(order[validation_count:])
    selected = {key: value for key, value in data.items()
                if not key.startswith("validation_") and key != "response_scales_si"}
    selected["validation_controls"] = data["validation_controls"][val_indices]
    selected["validation_targets"] = data["validation_targets"][val_indices]
    if response_scales is not None:
        selected["response_scales_si"] = np.asarray(response_scales, dtype=float)
    selected = validate_targets(selected)
    testing = {"controls": data["validation_controls"][test_indices],
               "targets": data["validation_targets"][test_indices]}
    if set(map(tuple, selected["validation_controls"])) & set(map(tuple, testing["controls"])):
        raise ValueError("Repeated held-out control rows crossed the validation/test split.")
    metadata = {"seed": seed, "validation_indices": val_indices.tolist(),
                "test_indices": test_indices.tolist(), "source_heldout_count": count,
                "validation_count": validation_count, "test_count": count - validation_count,
                "response_scales_si": selected["response_scales_si"].tolist(),
                "scale_source": "explicit" if response_scales is not None else "validation_std"}
    return selected, testing, metadata


def tune_regularization(data, *, n, centers, kernel, rho, lambdas, directory,
                        seconds_per_fit=60, maxiter=3000, gtol=1e-9,
                        validation_fraction=0.5, seed=604516, response_scales=None, input_sha256=None):
    """Evaluate each lambda on the same split; test only the selected reconstruction."""
    lambdas = sorted(set(float(value) for value in lambdas))
    if not lambdas or not all(np.isfinite(value) and value > 0 for value in lambdas):
        raise ValueError("Every regularization parameter must be positive and finite.")
    positive_integer(n, "N")
    positive_integer(centers, "M")
    positive_integer(maxiter, "maxiter")
    if not np.all(np.isfinite([seconds_per_fit, gtol])) or min(seconds_per_fit, gtol) <= 0:
        raise ValueError("Time budgets and gradient tolerance must be positive and finite.")
    selected_data, test_data, metadata = split_heldout(
        data, validation_fraction=validation_fraction, seed=seed, response_scales=response_scales
    )
    if n > len(selected_data["design_controls"]) or not 2 <= centers < 513:
        raise ValueError("Use available design rows and 2 <= M < 513.")
    Basis(Model(), kernel, centers, rho)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    config = {"N": n, "M": centers, "kernel": kernel, "rho": rho, "lambdas": lambdas,
              "seconds_per_fit": seconds_per_fit, "maxiter": maxiter, "gtol": gtol,
              "split": metadata, "input_sha256": input_sha256, "environment": environment(),
              "selection_rule": "minimum validation NRMSE among converged physical candidates"}
    (directory / "tuning_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(directory / "selection_targets.npz", **selected_data)
    np.savez_compressed(directory / "test_targets.npz", **test_data)
    (directory / "split.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    candidates, best = [], None
    started = perf_counter()
    for i, regularization in enumerate(lambdas, 1):
        candidate_directory = directory / f"candidate_{i:03d}"
        candidate_directory.mkdir()
        row = {key: None for key in FIELDS}
        row.update(candidate=i, **{"lambda": regularization}, eligible=False, converged=False)
        fit_start = perf_counter()
        try:
            runner = partial(fit_regularized, regularization=regularization,
                             max_seconds=seconds_per_fit, gtol=gtol, directory=candidate_directory)
            with threadpool_limits(1):
                summary, arrays = solve(
                    selected_data, n=n, centers=centers, kernel=kernel, rho=rho,
                    maxiter=maxiter, inverse_runner=runner,
                )
            fit, report = summary["fit"], summary["forward"]["validation"]
            row.update(converged=fit["converged"], solver_status=fit["status"],
                       physics_loss=fit["final_equation_loss"],
                       half_rkhs_norm_squared=fit["half_rkhs_norm_squared"],
                       total_objective=fit["total_objective"], projected_gradient=fit["projected_gradient"],
                       validation_nrmse=summary["joint_nrmse"], validation_score=summary["score"])
            if report["rmse_si"] is not None:
                for axis, value in zip(("x_m", "z_m", "omega_rad_s"), report["rmse_si"], strict=True):
                    row[f"validation_rmse_{axis}"] = value
            row["eligible"] = bool(fit["converged"] and summary["score"] is not None)
            save_result(candidate_directory / "result", summary, arrays)
            if row["eligible"] and (best is None or summary["joint_nrmse"] < best[0]["joint_nrmse"]):
                best = summary, arrays, i, regularization
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row["error"] = str(exc)
        row["seconds"] = perf_counter() - fit_start
        candidates.append(row)
        write_table(directory / "lambda_candidates.csv", candidates, FIELDS)
        print(f"Lambda {i}/{len(lambdas)} | lambda={regularization:.3e}"
              f" | status={row['solver_status']} | validation E={row['validation_nrmse']}"
              f" | elapsed={perf_counter()-started:.1f} s", flush=True)

    if best is None:
        result = {"status": "no_converged_candidate", "candidate_count": len(candidates)}
        (directory / "selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result

    # The test responses enter the workflow only after the winner is fixed.
    summary, arrays, candidate, regularization = best
    with threadpool_limits(1):
        prediction, test_report = replay(
            Model(), Grid(Model(), VERIFY_POINTS), arrays["correction_m"],
            test_data["controls"], test_data["targets"],
        )
    test_nrmse = None
    if test_report["rmse_si"] is not None:
        normalized = np.asarray(test_report["rmse_si"]) / selected_data["response_scales_si"]
        test_nrmse = float(np.sqrt(np.mean(normalized**2)))
        if not np.isfinite(test_nrmse):
            raise ValueError("The test normalized error is nonfinite.")
    summary["forward"]["test"] = test_report
    summary["test_joint_nrmse"] = test_nrmse
    summary["test_score"] = 100 / (1 + test_nrmse) if test_nrmse is not None else None
    summary["selection"] = {"lambda": regularization, "candidate": candidate,
                            "criterion": "minimum validation NRMSE among converged physical candidates",
                            "on_search_boundary": regularization in (lambdas[0], lambdas[-1]),
                            "split": metadata}
    arrays.update(test_controls=test_data["controls"], test_targets=test_data["targets"],
                  test_predictions=prediction)
    save_result(directory / "best", summary, arrays)
    result = {"status": "ok" if test_nrmse is not None else "test_physical_failure",
              "lambda": regularization, "candidate": candidate,
              "validation_nrmse": summary["joint_nrmse"], "test_nrmse": test_nrmse,
              "result_directory": "best"}
    (directory / "selection.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result
