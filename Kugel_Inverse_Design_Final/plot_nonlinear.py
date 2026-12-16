"""Compare a nonlinear target curve with a saved reconstructed sleeve's outputs."""

import argparse
from pathlib import Path

from design.nonlinear_plot import plot_nonlinear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Saved reconstruction.npz.")
    parser.add_argument("--targets", type=Path, required=True, help="Nonlinear targets.npz.")
    parser.add_argument("--output", type=Path, help="Defaults to nonlinear_response.png beside the result.")
    args = parser.parse_args()
    output = args.output or args.result.parent / "nonlinear_response.png"
    try:
        saved = plot_nonlinear(args.result, args.targets, output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(saved.resolve())


if __name__ == "__main__":
    main()
