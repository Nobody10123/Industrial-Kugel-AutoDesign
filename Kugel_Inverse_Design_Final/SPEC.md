# Executable project contract

This specification defines the repository's interfaces and regression checks. Commands run from the repository root with Python 3.11 and the dependencies in `requirements.txt`.

## Single-stage reconstruction

`main.py INPUT --output DIRECTORY` reads a target JSON or numeric NPZ file and writes a new directory containing `summary.json` and `reconstruction.npz`. Defaults are N=15, M=40, Gaussian, rho=1, lambda=1e-10, a maximum of 3000 accepted optimization iterations, a 60-second optimization budget and scaled projected-gradient tolerance 1e-9.

The objective is the mean of the squared normalized physical residuals, divided by two, plus lambda times half the squared RKHS norm. Analytic gradients and the stacked residual Jacobian must include the same regularization scaling. Physical feasibility is checked at every evaluated candidate.

`--N`, `--M`, `--rho`, `--kernel`, `--regularization`, `--maxiter`, `--fit-seconds` and `--gtol` control the solve. A finite feasible result and a stationary result have distinct status fields. A successful CLI exit requires a scored physical result and verified optimizer convergence. Iteration limits and time limits cannot imply convergence.

## Input arrays

| Name | Shape | SI column order |
| --- | --- | --- |
| design_controls | D x 4 | Q in m3/s, Fx in N, Fz in N, torque in Nm |
| design_targets | D x 3 | x in m, z in m, omega in rad/s |
| validation_controls | V x 4 | Q, Fx, Fz, torque |
| validation_targets | V x 3 | x, z, omega |

All entries must be finite, every flow must be positive, 1 <= N <= D, 2 <= M < 513 and V >= 2. Design and held-out controls must be disjoint. NPZ loading disables pickle. Malformed arrays, invalid parameters and missing required keys produce an actionable error and exit code 2.

Optional `response_scales_si` has three positive finite entries. It defines normalization reference scales, allowing constant-response goals. Otherwise use the population standard deviation of validation targets, independently for each column. Missing or failed forward responses retain their indices and reasons, and prevent complete-split aggregate scoring.

## Automatic regularization selection

`tune_regularization.py` creates a reproducible validation/test partition of the input held-out pool. The default 80-row pool becomes 40 validation and 40 test conditions using seed 604516. The design set supplies all inverse fitting data. Validation normalization uses validation targets only.

Every lambda candidate runs independently with the same design and validation inputs. Select the minimum validation normalized RMSE among candidates that converge and pass the physical checks. Evaluate test responses exactly once after selection. Test error cannot affect the choice. Log failed or unconverged candidates, solver status, objective components and validation errors. Record input hash, parameters, environment and split indices.

The default logarithmic grid is 1e-10 through 1e-2 inclusive, with nine points. Explicit positive values can be supplied with `--lambdas`. A finite grid establishes its best eligible candidate. Output folders are created exclusively. A run without an eligible candidate returns exit code 2 and preserves logs.

## Known-answer cases

1. **Quadratic regularized solution.** For residual A alpha - b, N observations and positive-definite Gram matrix K, the unconstrained optimum satisfies `(A.T A / N + lambda K) alpha = A.T b / N`. The regression suite compares the actual optimizer's result with that independent linear-system answer.
2. **Analytic gradients.** Central finite differences must agree with the one-stage objective gradient on a small quadratic problem. Its stacked-Jacobian curvature must agree with `A.T A / N + lambda K`.
3. **Perfect predictions.** Identical target and prediction arrays produce zero RMSE, zero joint normalized error and score 100.
4. **Invalid and failed inputs.** Missing arrays, object NPZ payloads, nonpositive scales, invalid dimensions and bad iteration counts fail clearly. Physical failures withhold aggregate split metrics. Deadline and iteration exits preserve a feasible state with `converged=false`.
5. **Validation isolation.** Modifying reserved test responses must leave validation normalization unchanged. Test replay occurs after every candidate fit and cannot retune the winner.
6. **Nonlinear CLI workflow.** Fit the bundled selected-data input through `main.py`, read its exported files and check them with `verify_demo.py`. All 15 design and 40 validation conditions must pass physical checks and the solver must report convergence. Recomputed RMSE must match the exported summary. Portable regression ceilings are joint error <1e-3 and per-axis RMSE below [5e-9 m, 1e-9 m, 1e-4 rad/s]. These ceilings detect regressions across numerical platforms. The README reports measured errors directly.

The bundled selected-search result additionally includes 40 test predictions. `verify_demo.py` verifies their errors and physical counts. Shape coefficients can vary along weakly observable directions, so exact coefficient equality is not an acceptance condition.

## Reproduction

```powershell
python -m unittest discover -s tests -v
python verify_demo.py
python main.py examples/regularized15/selection_targets.npz --output outputs/demo
python verify_demo.py --result outputs/demo
python plot_nonlinear.py outputs/demo/reconstruction.npz --targets examples/regularized15/selection_targets.npz
```

The example target map is generated by a known-feasible reference sleeve at a finer forward grid. Reference geometry is outside the inverse input archive. It defines a synthetic nonlinear operating-path benchmark.
