"""Plot a saved correction and its design/validation forward outputs."""

import argparse
from pathlib import Path

from design.visualization import plot_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Path to reconstruction.npz.")
    parser.add_argument("--output", type=Path, help="Defaults to response_comparison.png beside the result.")
    args = parser.parse_args()
    output = args.output or args.result.parent / "response_comparison.png"
    try:
        result = plot_result(args.result, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(result.resolve())


if __name__ == "__main__":
    main()
