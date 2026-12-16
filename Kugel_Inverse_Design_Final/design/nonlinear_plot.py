"""Show nonlinear target curves and saved forward samples against inlet flow."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .visualization import AXES, DESIGN_COLOR, INK, SHAPE_COLOR, VALIDATION_COLOR, _style, load_result


def plot_nonlinear(source, target_path, output):
    """Plot the continuous target relation with design and random output points."""
    result = load_result(source)
    splits = ("design", "validation", "test") if "test_targets" in result else ("design", "validation")
    with np.load(target_path, allow_pickle=False) as saved:
        required = {"curve_controls", "curve_targets", "design_controls", "design_targets",
                    "validation_controls", "validation_targets"}
        missing = required - set(saved.files)
        if missing:
            raise ValueError(f"Target archive is missing arrays: {', '.join(sorted(missing))}.")
        targets = {key: np.asarray(saved[key], dtype=float) for key in required}
    with np.load(source, allow_pickle=False) as saved:
        controls = {split: np.asarray(saved[f"{split}_controls"], dtype=float) for split in splits}
    curve_u, curve_y = targets["curve_controls"], targets["curve_targets"]
    if curve_u.ndim != 2 or curve_u.shape[1] != 4 or len(curve_u) < 3:
        raise ValueError("curve_controls must have at least three rows and four columns.")
    if curve_y.shape != (len(curve_u), 3) or not np.isfinite(curve_y).all():
        raise ValueError("curve_targets must contain three finite outputs per curve point.")
    if not np.isfinite(curve_u).all() or np.any(np.diff(curve_u[:, 0]) <= 0):
        raise ValueError("Curve inlet flows must be finite and strictly increasing.")
    for split in ("design", "validation"):
        n = len(result[f"{split}_targets"])
        if controls[split].shape != (n, 4):
            raise ValueError(f"Expected four controls for each {split} prediction.")
        if not (np.array_equal(controls[split], targets[f"{split}_controls"][:n])
                and np.array_equal(result[f"{split}_targets"], targets[f"{split}_targets"][:n])):
            raise ValueError("The target file does not match the saved reconstruction conditions.")
    if "test" in splits:
        if controls["test"].shape != (len(result["test_targets"]), 4) or not np.isfinite(controls["test"]).all():
            raise ValueError("Test controls must be finite and match the saved test predictions.")

    figure = Figure(figsize=(11.4, 7.6), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.18, hspace=0.53, wspace=0.28)
    figure.text(0.10, 0.955, "Nonlinear response design", color=INK, fontsize=19, weight="bold", va="top")
    figure.text(0.10, 0.905, "Continuous target curves and fixed-design forward outputs", color=INK,
                fontsize=10, va="top")
    shape = axes[0, 0]
    shape.plot(np.rad2deg(result["theta_rad"]), result["correction_m"]*1e6,
               color=SHAPE_COLOR, linewidth=2)
    shape.axhline(0, color="#8392a3", linewidth=0.8, linestyle="--")
    shape.set_title("Designed sleeve correction", loc="left", color=INK, fontsize=11, weight="bold")
    shape.set_xlabel("Angle (degrees)", color=INK)
    shape.set_ylabel("Surface offset (µm)", color=INK)
    _style(shape)

    valid = {split: np.isfinite(result[f"{split}_predictions"]).all(axis=1)
             for split in splits}
    for column, (axis, (title, unit, scale)) in enumerate(zip(axes.flat[1:], AXES, strict=True)):
        axis.plot(curve_u[:, 0]*1e4, curve_y[:, column]*scale,
                  color=SHAPE_COLOR, linewidth=2, zorder=2)
        styles = [("validation", VALIDATION_COLOR, "o", 21)]
        if "test" in splits:
            styles.append(("test", "#79599d", "P", 25))
        styles.append(("design", DESIGN_COLOR, "D", 30))
        for split, color, marker, size in styles:
            keep = valid[split]
            axis.scatter(controls[split][keep, 0]*1e4, result[f"{split}_predictions"][keep, column]*scale,
                         color=color, marker=marker, s=size, alpha=0.8, edgecolors="white",
                         linewidths=0.4, zorder=3)
        axis.set_title(title, loc="left", color=INK, fontsize=11, weight="bold")
        axis.set_xlabel("Inlet flow (10⁻⁴ m³/s)", color=INK)
        axis.set_ylabel(f"Response ({unit})", color=INK)
        _style(axis)
    handles = [
        Line2D([], [], color=SHAPE_COLOR, linewidth=2, label="Target response"),
        Line2D([], [], color=DESIGN_COLOR, marker="D", linestyle="none", label="Design output"),
        Line2D([], [], color=VALIDATION_COLOR, marker="o", linestyle="none", label="Validation output"),
    ]
    if "test" in splits:
        handles.append(Line2D([], [], color="#79599d", marker="P", linestyle="none", label="Test output"))
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.075),
                  ncols=len(handles), frameon=False, fontsize=9)
    counts = [f"{split.capitalize()} physical outputs {np.count_nonzero(mask)}/{len(mask)}"
              for split, mask in valid.items()]
    figure.text(0.10, 0.035, " · ".join(counts), fontsize=9, color=INK)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    return output
