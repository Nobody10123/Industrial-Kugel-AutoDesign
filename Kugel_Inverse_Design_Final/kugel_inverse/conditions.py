"""Known operating conditions, residual scales, and repeatable condition selection."""
from dataclasses import dataclass
from math import isfinite, pi

import numpy as np

OPERATING_FIELDS = ("Q_in_m3_s", "target_Fx_N", "target_Fz_N", "applied_torque_Nm")
OBS_FIELDS = ("Q_in_m3_s", "x_m", "z_m", "omega_rad_s", "target_Fx_N", "target_Fz_N", "applied_torque_Nm")
FORCE_FLOOR_N = 1.0
OMEGA_FLOOR_RAD_S = 1e-8
PRESSURE_TOL = 1e-12


@dataclass(frozen=True)
class Model:
    radius_m: float = 0.50
    length_m: float = 0.30
    clearance_m: float = 0.00029
    phi_rad: float = 0.60
    viscosity_Pa_s: float = 0.001
    target_Fx_N: float = 0.0
    target_Fz_N: float = pi * 0.50**2 * 0.30 * 2750 * 9.81
    min_gap_fraction: float = 0.05
    applied_torque_Nm: float = 0.0

    def __post_init__(self):
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and isfinite(value) for value in vars(self).values()):
            raise ValueError("Model parameters must be finite numbers.")
        if min(self.radius_m, self.length_m, self.clearance_m,
               self.viscosity_Pa_s, self.target_Fz_N) <= 0:
            raise ValueError("Dimensions, viscosity and nominal vertical load must be positive.")
        if not (0 < self.phi_rad < pi/2 and 0 < self.min_gap_fraction < 1):
            raise ValueError("Invalid half-arc angle or minimum film fraction.")


def residual_scales(model, q, forces):
    """Return one common force scale and one spin scale per condition."""
    force = np.maximum(FORCE_FLOOR_N, np.hypot(forces[..., 0], forces[..., 1]))
    omega = np.maximum(OMEGA_FLOOR_RAD_S, np.abs(q)/(model.length_m*model.radius_m*model.clearance_m))
    return np.stack((force, force, omega), axis=-1)


def width_rad(model, centers, rho):
    ell = rho * (2 * model.phi_rad / (centers - 1))
    if not isfinite(ell) or ell <= 0:
        raise ValueError("The kernel width must be positive and finite.")
    return ell


def design_coordinates(conditions):
    coordinates = np.column_stack((np.log(conditions[:, 0]), conditions[:, 1:]))
    span = np.ptp(coordinates, axis=0)
    return (coordinates - coordinates.min(axis=0)) / np.where(span > 0, span, 1.0)


def order_conditions(model, conditions, *, effective=False, count=None):
    """Select a nested design by distance to the nearest already selected row."""
    if effective:
        coordinates = conditions[:, 1:] / conditions[:, :1]
        span = np.ptp(coordinates, axis=0)
        x = (coordinates-coordinates.min(axis=0))/np.where(span > 0, span, 1.0)
    else:
        x = design_coordinates(conditions)
    loads = conditions[:, 1:]
    nominal = [model.target_Fx_N, model.target_Fz_N]
    from_nominal = np.hypot(*(loads - nominal).T)
    q_mid = 0.5 * (np.log(conditions[:, 0].min()) + np.log(conditions[:, 0].max()))
    first = int(np.lexsort((np.abs(np.log(conditions[:, 0]) - q_mid), from_nominal))[0])
    # A horizontal reversal receives more weight than a single vertical or flow change.
    x[:, 0 if effective else 1] *= 2.0
    remaining = np.full(len(conditions), np.inf)
    order = []
    index = first
    for _ in range(len(conditions) if count is None else count):
        order.append(index)
        remaining = np.minimum(remaining, np.sum((x-x[index])**2, axis=1))
        remaining[index] = -np.inf
        index = int(np.argmax(remaining))
    return np.asarray(order, dtype=np.int64)


def flow_indices(count, n):
    """Original one-load selection for data saved in the flow-only schema."""
    if not 1 <= n <= count:
        raise ValueError(f"N must be between 1 and {count}.")
    if n == 1:
        return np.array([(count-1)//2], dtype=np.int64)
    indices = [0, count-1]
    while len(indices) < n:
        i = max(range(len(indices)-1), key=lambda j: indices[j+1]-indices[j])
        indices.insert(i+1, (indices[i]+indices[i+1])//2)
    return np.asarray(indices, dtype=np.int64)


def torque_rhs(model, flow, applied_torque_Nm=None):
    """Imposed drive moment divided by the viscous torque scale (SI)."""
    torque = model.applied_torque_Nm if applied_torque_Nm is None else applied_torque_Nm
    return torque * model.clearance_m**2 / (
        model.viscosity_Pa_s * model.radius_m**2 * flow)


def schedule_matrix(schedule, model):
    """Older archives encode torque once per model; new archives encode it in every row."""
    explicit = ["applied_torque_Nm" in row for row in schedule]
    if any(explicit) and not all(explicit):
        raise ValueError("Incomplete applied torque schedule.")
    return np.array([[*(row[k] for k in OPERATING_FIELDS[:3]),
                      row.get("applied_torque_Nm", model.applied_torque_Nm)]
                     for row in schedule], dtype=float)
