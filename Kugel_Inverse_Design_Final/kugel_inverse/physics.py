"""Reduced thin-film physics and its derivative on the measured centers."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .conditions import PRESSURE_TOL, residual_scales, torque_rhs
from .kernels import FINAL_KERNEL, kernel_matrix

ACTIVE_TOL = 1e-8


class InfeasibleGeometry(ValueError):
    """The trial violates the full-film model's physical constraints."""


@lru_cache(maxsize=12)
def geometry_matrices(phi, points, count, ell, kernel):
    theta = np.linspace(-phi, phi, points)
    theta[points//2] = 0.0
    centers = np.linspace(-phi, phi, count)
    basis = kernel_matrix(kernel, theta, centers, ell)
    gram = kernel_matrix(kernel, centers, centers, ell)
    for array in (theta, centers, basis, gram):
        array.setflags(write=False)
    return theta, centers, basis, gram


def rim_primitive(slope, step):
    """Integrate from a rim with zero pressure, including the odd Simpson nodes."""
    a, b, c = slope[:, :-2:2], slope[:, 1::2], slope[:, 2::2]
    pressure = np.empty_like(slope)
    pressure[:, 0] = 0
    pressure[:, 2::2] = np.cumsum((step/3)*(a + 4*b + c), axis=1)
    pressure[:, 1::2] = pressure[:, :-2:2] + (step/12)*(5*a + 8*b - c)
    return pressure


def rim_weights(node, points, step):
    """Weights for one value of rim_primitive, needed at an active pressure bound."""
    weights = np.zeros(points)
    paired = node - node % 2
    if paired:
        weights[:paired+1] = step/3
        weights[1:paired:2] *= 4
        weights[2:paired:2] *= 2
    if node % 2:
        weights[paired:paired+3] += (step/12)*np.array([5, 8, -1])
    return weights


@dataclass
class Evaluation:
    data_loss: float
    gradient: np.ndarray
    normalized_residual: np.ndarray
    left_fraction: np.ndarray
    min_interior_pressure_Pa: np.ndarray
    active_normals: np.ndarray
    jacobian: np.ndarray | None = None
    profile_jacobian: np.ndarray | None = None


class JointObjective:
    """Reduced physics for one RKHS expansion shared by N load-flow rows."""

    def __init__(self, model, rows, centers_count, points, ell, kernel=FINAL_KERNEL, *, geometry=None):
        self.model = model
        self.theta, self.centers, self.basis, self.kernel = geometry if geometry is not None else geometry_matrices(
            model.phi_rad, points, centers_count, ell, kernel)
        self.middle = points // 2
        self.step = model.phi_rad/self.middle
        sine, cosine = np.sin(self.theta), np.cos(self.theta)
        weights = (self.step/3)*np.ones(self.middle+1)
        weights[1:-1:2] *= 4
        weights[2:-1:2] *= 2
        left, right = np.zeros(points), np.zeros(points)
        left[:self.middle+1], right[self.middle:] = weights, weights
        self.weight = left + right
        self.right = right
        # Each branch supplies its own weight at theta=0, where p' may jump.
        self.moments = np.array([cosine, sine])
        self.a_weights = np.column_stack((left, right, (self.weight*self.moments).T,
                                         right*cosine, right*sine))
        self.b_weights = self.a_weights[:, :4].copy()
        flow, x, z, omega_obs, fx, fz = rows[:, :6].T
        self.torque_rhs = torque_rhs(model, flow, rows[:, 6] if rows.shape[1] == 7 else None)
        self.scales = residual_scales(model, flow, rows[:, 4:6])
        c, r, L, mu = model.clearance_m, model.radius_m, model.length_m, model.viscosity_Pa_s
        self.gap_base = 1 - (x[:, None]/c)*sine + (z[:, None]/c)*cosine
        self.lowest_base_gap = self.gap_base.min(axis=0)
        self.gap_floor = model.min_gap_fraction
        self.pressure_scale = 12*mu*r*flow/(L*c**3)
        self.force_factor = L*r*self.pressure_scale[:, None]/self.scales[:, :2]
        self.omega_factor = flow/(L*r*c*self.scales[:, 2])
        self.target = np.column_stack((fx, fz, omega_obs))/self.scales

    def initial_coefficients(self):
        zero = np.zeros(len(self.centers))
        try:
            self.evaluate(zero)
            return zero
        except InfeasibleGeometry:
            pass
        coverage = self.basis.sum(axis=1)
        need = self.gap_floor + 0.10 - self.lowest_base_gap
        locations = need > 0
        if np.any(coverage[locations] <= 0):
            raise InfeasibleGeometry("The chosen M and ell cannot initialize the required gap.")
        level = max(0.05, float(np.max(need[locations]/coverage[locations], initial=0.0)))
        for _ in range(28):
            proposal = np.full_like(zero, level)
            try:
                self.evaluate(proposal)
                return proposal
            except InfeasibleGeometry as exc:
                last_error = str(exc)
                level *= 2
        raise InfeasibleGeometry(f"No feasible initial geometry found: {last_error}")

    def check_pressure(self, inverse2, inverse3, spin, left):
        middle = self.middle
        half_spin = 0.5*spin[:, None]
        dp_left = half_spin*inverse2[:, :middle+1] + left[:, None]*inverse3[:, :middle+1]
        dp_right = (1-left[:, None])*inverse3[:, :middle-1:-1] - half_spin*inverse2[:, :middle-1:-1]
        pressure = np.stack((rim_primitive(dp_left, self.step), rim_primitive(dp_right, self.step)), axis=1)
        interior = pressure[:, :, 1:]
        locations = interior.argmin(axis=2)
        minima = np.take_along_axis(interior, locations[:, :, None], axis=2)[:, :, 0]
        if not np.isfinite(pressure).all() or np.any(minima < -PRESSURE_TOL):
            raise InfeasibleGeometry("Negative gauge pressure in the film.")
        return minima, locations+1

    def active_constraint_normals(self, left, spin, inverse2, inverse3, inverse4,
                                  minima, locations, derivatives):
        """Coefficient-space normals at near-active flow and pressure inequalities."""
        near_left = np.flatnonzero(left <= ACTIVE_TOL)
        near_right = np.flatnonzero(1-left <= ACTIVE_TOL)
        near_pressure = np.argwhere(minima + PRESSURE_TOL <= ACTIVE_TOL)
        indices = np.unique(np.concatenate((near_left, near_right, near_pressure[:, 0])))
        if not len(indices):
            return np.empty((0, self.basis.shape[1]))
        s1, s2, A_sum, B_sum, C, determinant = derivatives
        dleft = (4*C[indices, None]*s1[indices]
                 - 0.5*B_sum[indices, None]*s2[indices])/determinant[indices, None]
        dspin = (A_sum[indices, None]*s2[indices]
                 - 6*B_sum[indices, None]*s1[indices])/determinant[indices, None]
        left_coeff, spin_coeff = dleft @ self.basis, dspin @ self.basis
        rows = [*left_coeff[np.searchsorted(indices, near_left)],
                *-left_coeff[np.searchsorted(indices, near_right)]]
        for i, side in near_pressure:
            k = np.searchsorted(indices, i)
            branch = slice(None, self.middle+1) if side == 0 else slice(None, self.middle-1, -1)
            sign = 1 if side == 0 else -1
            flux = left[i] if side == 0 else 1-left[i]
            weights = rim_weights(locations[i, side], self.middle+1, self.step)
            B = weights @ inverse2[i, branch]
            A = weights @ inverse3[i, branch]
            local = -sign*spin[i]*inverse3[i, branch] - 3*flux*inverse4[i, branch]
            rows.append(sign*(0.5*B*spin_coeff[k] + A*left_coeff[k])
                        + (weights*local) @ self.basis[branch])
        return np.asarray(rows)

    def evaluate(self, coefficients, profile=None, full_jacobian=False, *, max_data_loss=np.inf,
                 differentiate_profile=False):
        """Evaluate the data loss, skipping derivatives for a rejected trial."""
        if profile is None:
            profile = self.basis @ coefficients
        gap = self.gap_base + profile
        if gap.min() < self.gap_floor or not np.isfinite(gap).all():
            raise InfeasibleGeometry("Film thickness falls below the minimum.")

        inverse = 1.0/gap
        inverse2 = inverse**2
        inverse3 = inverse2*inverse
        A = inverse3 @ self.a_weights
        B = inverse2 @ self.b_weights
        C = inverse @ self.weight
        A_sum = A[:, 0]+A[:, 1]
        B_sum = B[:, 0]+B[:, 1]
        determinant = 4*C*A_sum-3*B_sum**2
        if not np.isfinite(determinant).all() or (determinant <= 0).any():
            raise InfeasibleGeometry("The torque and flow equations are numerically singular.")
        spin = (6*(A[:, 0]*B[:, 1]-A[:, 1]*B[:, 0]) + A_sum*self.torque_rhs)/determinant
        left = (A[:, 1]-0.5*B_sum*spin)/A_sum
        if not np.all((0 < left) & (left < 1)):
            raise InfeasibleGeometry("Both outlet flow rates must be strictly positive.")
        minima, locations = self.check_pressure(inverse2, inverse3, spin, left)

        # p'=12*mu*r*Q/(L*c^3) times the dimensionless pressure slope.
        # Integration by parts gives F_x=-L*r*int(p'*cos), F_z=-L*r*int(p'*sin).
        force = -self.force_factor*(0.5*spin[:, None]*B[:, 2:4]
                                    + left[:, None]*A[:, 2:4]-A[:, 4:6])
        residual = np.column_stack((force, self.omega_factor*spin))-self.target
        count = len(residual)
        data_loss = float(np.sum(residual**2)/(2*count))
        if not np.isfinite(data_loss):
            raise InfeasibleGeometry("The model residual is nonfinite.")
        if data_loss > max_data_loss:
            return None

        # Differentiate the inlet-pressure and zero-torque system M v=b.
        # s1 and s2 contain db/dH - (dM/dH)v for v=(Q_L/Q_in, spin).
        inverse4 = inverse3*inverse
        weighted_right = self.right-left[:, None]*self.weight
        spin_weight = spin[:, None]*self.weight
        s1 = -3*weighted_right*inverse4 + spin_weight*inverse3
        s2 = -12*weighted_right*inverse3 + 4*spin_weight*inverse2
        # Reverse the 2x2 torque/flow solve once per condition for the loss gradient.
        force_adjoint = -self.force_factor*residual[:, :2]
        left_adjoint = np.sum(A[:, 2:4]*force_adjoint, axis=1)
        spin_adjoint = 0.5*np.sum(B[:, 2:4]*force_adjoint, axis=1) + self.omega_factor*residual[:, 2]
        eta1 = (4*C*left_adjoint-6*B_sum*spin_adjoint)/determinant
        eta2 = (-0.5*B_sum*left_adjoint+A_sum*spin_adjoint)/determinant
        local_adjoint = force_adjoint @ self.moments
        field_gradient = np.sum((eta1[:, None]-local_adjoint)*s1 + eta2[:, None]*s2, axis=0)/count
        gradient = self.basis.T @ field_gradient

        jacobian = profile_jacobian = None
        if full_jacobian or differentiate_profile:
            dleft = (4*C[:, None]*s1-0.5*B_sum[:, None]*s2)/determinant[:, None]
            dspin = (A_sum[:, None]*s2-6*B_sum[:, None]*s1)/determinant[:, None]
            dforce = -self.force_factor[:, :, None]*(
                0.5*B[:, 2:4, None]*dspin[:, None, :]
                + A[:, 2:4, None]*dleft[:, None, :]
                - self.moments*s1[:, None, :])
            domega = self.omega_factor[:, None]*dspin
            field_jacobian = np.concatenate((dforce, domega[:, None, :]), axis=1).reshape(count*3, -1)
            if full_jacobian:
                jacobian = field_jacobian @ self.basis
            if differentiate_profile:
                profile_jacobian = field_jacobian
        active_normals = self.active_constraint_normals(
            left, spin, inverse2, inverse3, inverse4, minima, locations,
            (s1, s2, A_sum, B_sum, C, determinant))
        return Evaluation(data_loss, gradient, residual, left,
                          minima*self.pressure_scale[:, None], active_normals, jacobian, profile_jacobian)
