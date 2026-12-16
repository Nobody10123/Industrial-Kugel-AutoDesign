"""Centered-inlet 2-D Kugel lubrication model. Public quantities use SI units."""
from dataclasses import dataclass
import math

import numpy as np


from kugel_inverse.conditions import FORCE_FLOOR_N, PRESSURE_TOL, torque_rhs

EQUILIBRIUM_TOL = 1e-10
PRESSURE_FORCE_TOL = 2e-5


def load_scale(target):
    return max(FORCE_FLOOR_N, math.hypot(*target))


class InfeasibleEquilibrium(RuntimeError):
    """A candidate fails a physical or numerical acceptance test."""


def cumulative_pressure(gradient, step):
    """Cumulative integrals of quadratic interpolants on successive pairs of cells."""
    a, b, c = gradient[:-2:2], gradient[1::2], gradient[2::2]
    value = np.empty_like(gradient)
    value[0] = 0.0
    value[2::2] = np.cumsum((step / 3) * (a + 4*b + c))
    value[1::2] = value[:-2:2] + (step / 12) * (5*a + 8*b - c)
    return value


class Grid:
    def __init__(self, model, points=2049):
        if points < 5 or (points - 1) % 4:
            raise ValueError("points must equal 4*k+1 so each branch has an even cell count.")
        self.theta = np.linspace(-model.phi_rad, model.phi_rad, points)
        self.mid = points // 2
        self.theta[self.mid] = 0.0
        self.step = model.phi_rad / self.mid
        theta = self.on_branches(self.theta)
        self.sin, self.cos = np.sin(theta), np.cos(theta)
        self.weights = np.ones(self.mid + 1)
        self.weights[1:-1:2] = 4.0
        self.weights[2:-1:2] = 2.0
        self.weights *= self.step / 3

    def on_branches(self, data):
        # The inlet appears once on each branch. Its two pressure slopes differ.
        return np.stack((data[:self.mid + 1], data[self.mid:]))


@dataclass
class State:
    imposed_torque_scaled: float
    force_N: np.ndarray
    omega_rad_s: float
    left_fraction: float
    spin: float
    gap_ratio: np.ndarray
    pressure_slope: np.ndarray
    force_scale_N: float
    force_jacobian_N_per_m: np.ndarray | None
    equilibrium_tangent: np.ndarray | None = None


class Forward:
    """A fixed defect. evaluate() optionally returns the analytical force Jacobian."""

    def __init__(self, model, grid, g_m):
        self.model, self.grid = model, grid
        g_m = np.asarray(g_m, dtype=float)
        if g_m.shape != grid.theta.shape or not np.all(np.isfinite(g_m)):
            raise ValueError("g_m must be a finite SI profile on grid.theta.")
        self.base_gap = 1.0 + grid.on_branches(g_m) / model.clearance_m
        self.target = np.array([model.target_Fx_N, model.target_Fz_N])

    def evaluate(self, center_m, q_in, jacobian=False, *, dg_dalpha_m=None, target_N=None, applied_torque_Nm=None):
        """At equilibrium, a supplied profile direction returns d(x,z,omega)/dalpha."""
        if not math.isfinite(q_in) or q_in <= 0:
            raise ValueError("Q_in must be positive and finite.")
        m, grid = self.model, self.grid
        x, z = np.asarray(center_m, dtype=float) / m.clearance_m
        H = self.base_gap - x*grid.sin + z*grid.cos
        if not np.all(np.isfinite(H)) or H.min() <= m.min_gap_fraction:
            raise InfeasibleEquilibrium("Film touches the minimum allowed gap.")
        inv = 1.0 / H
        inv2, inv3 = inv*inv, inv*inv*inv
        weights = grid.weights
        a = (inv3 * weights).sum(axis=1)
        b = (inv2 * weights).sum(axis=1)
        c = (inv * weights).sum()
        a_total, b_total = a.sum(), b.sum()
        # Unknowns are Q_L/Q_in and spin = L*r*clearance*omega/Q_in.
        # Rows enforce inlet pressure continuity and imposed rotor torque.
        matrix = np.array([[a_total, b_total/2], [6*b_total, 4*c]])
        moment = torque_rhs(m, q_in, applied_torque_Nm)
        left, spin = np.linalg.solve(matrix, [a[1], 6*b[1] + moment])
        flux = np.array([-left, 1-left])[:, None]
        slope = (spin/2)*inv2 - flux*inv3
        force_scale = 12*m.viscosity_Pa_s*m.radius_m**2*q_in / m.clearance_m**3

        def integrate_force(slopes):
            # Integration by parts, with p=0 at both rims and continuous inlet p.
            weighted = slopes * weights
            return -force_scale*np.array([(weighted*grid.cos).sum(),
                                         (weighted*grid.sin).sum()])

        force = integrate_force(slope)
        omega_scale = q_in/(m.length_m*m.radius_m*m.clearance_m)
        derivative, response = None, None
        if jacobian or dg_dalpha_m is not None:
            directions = [-grid.sin, grid.cos]
            if dg_dalpha_m is not None:
                direction = np.asarray(dg_dalpha_m, dtype=float)
                if direction.shape != grid.theta.shape or not np.all(np.isfinite(direction)):
                    raise ValueError("Provide one finite dg/dalpha on the full grid.")
                target = self.target if target_N is None else np.asarray(target_N)
                if np.max(np.abs(force-target))/load_scale(target) > 1e-8:
                    raise ValueError("Evaluate a profile sensitivity at a force-balanced center.")
                directions.append(grid.on_branches(direction)/m.clearance_m)
            inv4 = inv3*inv
            partial_force = np.empty((2, len(directions)))
            partial_spin = np.empty(len(directions))
            for k, dH in enumerate(directions):
                w_dH = weights*dH
                da = -3*(w_dH*inv4).sum(axis=1)
                db = -2*(w_dH*inv3).sum(axis=1)
                dc = -(w_dH*inv2).sum()
                # Differentiate M v = b as M dv = db - dM v.
                rhs = [da[1]-left*da.sum()-spin*db.sum()/2,
                       6*db[1]-6*left*db.sum()-4*spin*dc]
                dleft, dspin = np.linalg.solve(matrix, rhs)
                dslope = (dspin/2)*inv2 + dleft*inv3 + (3*flux*inv4-spin*inv3)*dH
                partial_force[:, k] = integrate_force(dslope)
                partial_spin[k] = dspin
            derivative = partial_force[:, :2]/m.clearance_m
            if dg_dalpha_m is not None:
                # At fixed loads, F_center * dcenter/dalpha + F_alpha = 0.
                dcenter = np.linalg.solve(derivative, -partial_force[:, 2])
                dspin_total = partial_spin[2] + partial_spin[:2] @ (dcenter/m.clearance_m)
                response = np.r_[dcenter, omega_scale*dspin_total]

        omega = spin*q_in/(m.length_m*m.radius_m*m.clearance_m)
        return State(moment, force, float(omega), float(left), float(spin),
                     H, slope, force_scale, derivative, response)

    def equilibrium(self, q_in, start_m, tol=EQUILIBRIUM_TOL, *, target_N=None, applied_torque_Nm=None):
        target = self.target if target_N is None else np.asarray(target_N)
        scale = load_scale(target)
        center = np.array(start_m, dtype=float, copy=True)
        for iteration in range(1, 41):
            state = self.evaluate(center, q_in, jacobian=True, applied_torque_Nm=applied_torque_Nm)
            residual = state.force_N-target
            residual_norm = np.max(np.abs(residual))
            error = residual_norm / scale
            if error <= tol:
                return center, state, iteration
            try:
                newton = np.linalg.solve(state.force_jacobian_N_per_m, -residual)
            except np.linalg.LinAlgError as exc:
                raise InfeasibleEquilibrium("Singular force Jacobian.") from exc
            for reduction in range(22):
                trial = center + (0.5**reduction)*newton
                try:
                    candidate = self.evaluate(trial, q_in, applied_torque_Nm=applied_torque_Nm)
                except InfeasibleEquilibrium:
                    continue
                if np.max(np.abs(candidate.force_N-target)) < residual_norm:
                    center = trial
                    break
            else:
                raise InfeasibleEquilibrium("No feasible Newton step reduces the residual.")
        raise InfeasibleEquilibrium("Force balance did not converge in 40 iterations.")

    def quality(self, state, *, target_N=None):
        """Reconstruct p from both zero-pressure rims and independently integrate forces."""
        grid = self.grid
        target = self.target if target_N is None else np.asarray(target_N)
        scale = load_scale(target)
        dL, dR = state.pressure_slope
        pressure = np.stack((cumulative_pressure(dL, grid.step),
                             -cumulative_pressure(dR[::-1], grid.step)[::-1]))
        peak = float(np.max(np.abs(pressure)))
        if peak == 0 or not np.all(np.isfinite(pressure)):
            raise InfeasibleEquilibrium("Invalid pressure.")
        if not 0 < state.left_fraction < 1 or pressure.min() < -PRESSURE_TOL:
            raise InfeasibleEquilibrium("Reversed outlet flux or negative gauge pressure.")
        pw = pressure*grid.weights
        pressure_force = state.force_scale_N*np.array([-(pw*grid.sin).sum(),
                                                        (pw*grid.cos).sum()])
        signed_flux = np.array([-state.left_fraction, 1-state.left_fraction])[:, None]
        shear = 4*state.spin/state.gap_ratio - 6*signed_flux/state.gap_ratio**2
        weighted_shear = grid.weights*shear
        metrics = {
            "force_rel": float(np.max(np.abs(state.force_N-target))/scale),
            "pressure_force_rel": float(np.max(np.abs(pressure_force-target))/scale),
            "inlet_pressure_rel": float(abs(pressure[0, -1]-pressure[1, 0])/peak),
            "torque_rel": float(abs(weighted_shear.sum() - state.imposed_torque_scaled) / max(abs(weighted_shear).sum(), 1e-30)),
            "min_gap_m": float(state.gap_ratio.min()*self.model.clearance_m),
        }
        if (metrics["force_rel"] > 1.1*EQUILIBRIUM_TOL or metrics["pressure_force_rel"] > PRESSURE_FORCE_TOL
                or metrics["inlet_pressure_rel"] > EQUILIBRIUM_TOL or metrics["torque_rel"] > EQUILIBRIUM_TOL):
            raise InfeasibleEquilibrium(f"Pressure reconstruction or equilibrium check failed: {metrics}")
        return metrics
