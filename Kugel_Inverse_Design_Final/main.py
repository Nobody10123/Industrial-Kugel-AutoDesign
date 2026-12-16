"""Reconstruct a fixed-base sleeve correction from prescribed response data."""

import argparse
import hashlib
from functools import partial
import numpy as np
from threadpoolctl import threadpool_limits
from design.api import load_targets, save_result, solve
from design.cli import common, options
from kugel_inverse.kernels import KERNELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--N", type=int, default=15)
    parser.add_argument("--M", type=int, default=40)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--kernel", choices=KERNELS, default="gaussian")
    parser.add_argument("--regularization", type=float, default=1e-10, help="Weight of the RKHS penalty.")
    parser.add_argument("--fit-seconds", type=float, default=60)
    parser.add_argument("--gtol", type=float, default=1e-9)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    try:
        settings = options(args)
        from design.regularized import fit_regularized
        runner = partial(fit_regularized, regularization=args.regularization,
                         max_seconds=args.fit_seconds, gtol=args.gtol)
        with threadpool_limits(1):
            summary, arrays = solve(load_targets(args.input), n=args.N, centers=args.M,
                                    rho=args.rho, kernel=args.kernel, inverse_runner=runner, **settings)
        summary["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
        save_result(args.output, summary, arrays)
    except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    fit = summary["fit"]
    print(f"Score {summary['score']} | status {fit['status']}")
    print(args.output.resolve())
    return 0 if summary["score"] is not None and fit["converged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
