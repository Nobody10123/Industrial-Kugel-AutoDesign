"""Create a known-feasible nonlinear design benchmark."""

import argparse
from pathlib import Path

from design.nonlinear import build_targets, save_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/nonlinear"))
    parser.add_argument("--design-count", type=int, default=15)
    parser.add_argument("--validation-count", type=int, default=80)
    parser.add_argument("--curve-count", type=int, default=201)
    parser.add_argument("--seed", type=int, default=604515)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    try:
        arrays, reference, metadata = build_targets(
            design_count=args.design_count, validation_count=args.validation_count,
            curve_count=args.curve_count, seed=args.seed,
        )
        save_targets(args.output, arrays, reference, metadata)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Generated {args.design_count} design and {args.validation_count} validation conditions.")
    print(f"Reference correction range {metadata['reference_correction_range_um']} um")
    print((args.output / "targets.npz").resolve())


if __name__ == "__main__":
    main()
