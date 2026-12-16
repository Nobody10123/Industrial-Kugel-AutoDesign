"""Publish complete candidate tables after each evaluated parameter."""

import csv
from pathlib import Path


def write_table(path, rows, fields):
    path = Path(path)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
