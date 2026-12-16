"""Shared command-line solver controls."""

from pathlib import Path
from .api import positive_integer


def common(parser):
    parser.add_argument("input", type=Path, help="Target JSON or NPZ file.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maxiter", type=int, default=3000)


def options(args):
    values = {"maxiter": args.maxiter}
    for name, value in values.items():
        positive_integer(value, name)
    return values
