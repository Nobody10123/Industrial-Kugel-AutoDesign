"""Tune a one-stage RKHS penalty on validation data, then evaluate the test set."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from design.api import load_targets
from design.selection import tune_regularization
from kugel_inverse.kernels import KERNELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--N", type=int, default=15)
    parser.add_argument("--M", type=int, default=40)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--kernel", choices=KERNELS, default="gaussian")
    parser.add_argument("--lambda-min", type=float, default=1e-10)
    parser.add_argument("--lambda-max", type=float, default=1e-2)
    parser.add_argument("--lambda-count", type=int, default=9)
    parser.add_argument("--lambdas", type=float, nargs="+", help="Explicit candidates override the log grid.")
    parser.add_argument("--seconds-per-fit", type=float, default=60)
    parser.add_argument("--maxiter", type=int, default=3000)
    parser.add_argument("--gtol", type=float, default=1e-9)
    parser.add_argument("--validation-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=604516)
    parser.add_argument("--response-scales-si", type=float, nargs=3, metavar=("X", "Z", "OMEGA"))
    args = parser.parse_args()
    if not np.isfinite(args.rho) or args.rho <= 0:
        parser.error("rho must be positive and finite.")
    if args.lambdas is None and not (0 < args.lambda_min < args.lambda_max < np.inf and args.lambda_count >= 2):
        parser.error("Use positive ordered lambda bounds and at least two samples.")
    lambdas = args.lambdas
    if lambdas is None:
        lambdas = np.geomspace(args.lambda_min, args.lambda_max, args.lambda_count)
    try:
        result = tune_regularization(
            load_targets(args.input), n=args.N, centers=args.M, kernel=args.kernel, rho=args.rho,
            lambdas=lambdas, directory=args.output, seconds_per_fit=args.seconds_per_fit,
            maxiter=args.maxiter, gtol=args.gtol, validation_fraction=args.validation_fraction,
            seed=args.split_seed, response_scales=args.response_scales_si,
            input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        )
    except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
