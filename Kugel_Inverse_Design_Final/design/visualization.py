"""Plot exported sleeve corrections and fixed-shape response checks."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


INK = "#24364b"
DESIGN_COLOR = "#b45d2c"
VALIDATION_COLOR = "#287d80"
SHAPE_COLOR = "#24559a"
AXES = (("Horizontal position", "µm", 1e6),
        ("Vertical position", "µm", 1e6),
        ("Angular velocity", "rad/s", 1.0))


def load_result(path):
    """Read numeric result arrays without pickle or solver imports."""
    with np.load(path, allow_pickle=False) as saved:
        required = ("theta_rad", "correction_m", "design_targets", "design_predictions",
                    "validation_targets", "validation_predictions")
        missing = set(required) - set(saved.files)
        if missing:
            raise ValueError(f"Result is missing arrays: {', '.join(sorted(missing))}.")
        arrays = {key: np.asarray(saved[key], dtype=float) for key in required}
        if "test_targets" in saved.files or "test_predictions" in saved.files:
            if not {"test_targets", "test_predictions"} <= set(saved.files):
                raise ValueError("Test targets and predictions must be supplied together.")
            arrays.update({key: np.asarray(saved[key], dtype=float)
                           for key in ("test_targets", "test_predictions")})
    theta, correction = arrays["theta_rad"], arrays["correction_m"]
    if theta.ndim != 1 or len(theta) < 2 or correction.shape != theta.shape:
        raise ValueError("theta_rad and correction_m must be matching one-dimensional arrays.")
    if not np.isfinite(theta).all() or not np.isfinite(correction).all():
        raise ValueError("The saved correction and angular coordinates must be finite.")
    splits = ("design", "validation", "test") if "test_targets" in arrays else ("design", "validation")
    for split in splits:
        target, prediction = arrays[f"{split}_targets"], arrays[f"{split}_predictions"]
        if target.ndim != 2 or target.shape[1] != 3 or not len(target):
            raise ValueError(f"{split}_targets must have shape (rows, 3).")
        if prediction.shape != target.shape or not np.isfinite(target).all():
            raise ValueError(f"Expected matching predictions and finite targets for {split}.")
    return arrays


def _style(axis):
    axis.set_axisbelow(True)
    axis.grid(color="#e5ebef", linewidth=0.7)
    axis.spines["right"].set_visible(False)
    axis.spines["top"].set_visible(False)
    axis.tick_params(labelsize=9, colors=INK)


def plot_result(source, output):
    """Save a 2-by-2 correction and response comparison from one result archive."""
    arrays = load_result(source)
    figure = Figure(figsize=(10.2, 7.5), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.subplots_adjust(left=0.10, right=0.97, top=0.87, bottom=0.19,
                           hspace=0.52, wspace=0.34)
    figure.text(0.10, 0.955, "Sleeve correction and forward validation", color=INK,
                fontsize=17, weight="bold", va="top")

    # Exported correction. Coefficients are already evaluated on the saved grid.
    shape = axes[0, 0]
    shape.plot(np.rad2deg(arrays["theta_rad"]), arrays["correction_m"] * 1e6,
               color=SHAPE_COLOR, linewidth=2)
    shape.axhline(0, color="#8392a3", linewidth=0.8, linestyle="--")
    shape.set_title("Sleeve correction", loc="left", color=INK, fontsize=11, weight="bold")
    shape.set_xlabel("Angle (degrees)", color=INK)
    shape.set_ylabel("Surface offset (µm)", color=INK)
    _style(shape)

    # Incomplete forward solutions remain visible in the figure's status line.
    valid = {split: np.isfinite(arrays[f"{split}_predictions"]).all(axis=1)
             for split in ("design", "validation")}
    for column, (axis, (title, unit, scale)) in enumerate(zip(axes.flat[1:], AXES, strict=True)):
        values = []
        for split, color, marker, size in (("design", DESIGN_COLOR, "D", 35),
                                           ("validation", VALIDATION_COLOR, "o", 21)):
            targets = arrays[f"{split}_targets"][:, column] * scale
            predictions = arrays[f"{split}_predictions"][:, column] * scale
            keep = valid[split]
            values.extend(targets.tolist())
            values.extend(predictions[keep].tolist())
            axis.scatter(targets[keep], predictions[keep], color=color, marker=marker,
                         s=size, alpha=0.78, linewidths=0.3, edgecolors="white", zorder=3)
        lower, upper = min(values), max(values)
        margin = max((upper - lower) * 0.06, max(abs(lower), abs(upper)) * 0.01, 1e-6)
        limits = lower - margin, upper + margin
        axis.plot(limits, limits, color="#8b97a3", linewidth=1, linestyle="--")
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_title(title, loc="left", color=INK, fontsize=11, weight="bold")
        axis.set_xlabel(f"Target ({unit})", color=INK)
        axis.set_ylabel(f"Forward output ({unit})", color=INK)
        _style(axis)

    figure.legend(handles=[
        Line2D([], [], color=DESIGN_COLOR, marker="D", linestyle="none", label="Design conditions"),
        Line2D([], [], color=VALIDATION_COLOR, marker="o", linestyle="none", label="Validation conditions"),
        Line2D([], [], color="#8b97a3", linestyle="--", label="Target = output"),
    ], loc="lower center", bbox_to_anchor=(0.53, 0.075), ncols=3, frameon=False, fontsize=9)
    status = [f"{split.capitalize()} unavailable solutions {np.count_nonzero(~mask)}/{len(mask)}"
              for split, mask in valid.items()]
    figure.text(0.10, 0.035, " · ".join(status), fontsize=9, color=INK)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    return output
