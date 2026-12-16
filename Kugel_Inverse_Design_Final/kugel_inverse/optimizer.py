"""Feasible damped Gauss–Newton and L-BFGS for the two stages."""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from .physics import ACTIVE_TOL, Evaluation, InfeasibleGeometry


@dataclass
class Fit:
    coefficients: np.ndarray
    evaluation: Evaluation
    history: list
    status: str
    iterations: int
    evaluations: int
    gradient_norm: float


@dataclass(frozen=True)
class AugmentedObjective:
    factor: np.ndarray
    loss_cap: float
    delta: float
    multiplier: float
    penalty: float

    def violation(self, loss):
        return (loss-self.loss_cap)/self.delta

    def reaction(self, loss):
        return max(0.0, self.multiplier+self.penalty*self.violation(loss))

    def norm(self, coefficients):
        field = self.factor @ coefficients
        return float(0.5*(field @ field))

    def value(self, coefficients, loss):
        reaction = self.reaction(loss)
        return self.norm(coefficients) + 0.5*reaction*(reaction/self.penalty)

    def gradient(self, coefficients, state):
        return (self.factor.T @ (self.factor @ coefficients)
                + (self.reaction(state.data_loss)/self.delta)*state.gradient)

    def max_data_loss(self, coefficients, limit):
        available = limit-self.norm(coefficients)
        if available < 0:
            return -np.inf
        root = np.sqrt(2*self.penalty*available)
        return self.loss_cap + self.delta*((root-self.multiplier)/self.penalty)


def direction_lbfgs(gradient, memory):
    value = gradient.copy()
    factors = []
    for step, change, inverse_curvature in reversed(memory):
        factor = inverse_curvature*(step @ value)
        factors.append(factor)
        value -= factor*change
    if memory:
        step, change, _ = memory[-1]
        value *= (step @ change)/(change @ change)
    for (step, change, inverse_curvature), factor in zip(memory, reversed(factors)):
        value += step*(factor-inverse_curvature*(change @ value))
    return -value


def conditioning(problem, state, augmented):
    # QR of the stacked factors handles the different force scales without
    # squaring the condition number of the data Jacobian.
    jacobian = state.jacobian/np.sqrt(len(problem.target))
    identity = np.eye(jacobian.shape[1])
    damping = np.clip(2e-3*np.sqrt(2*state.data_loss), 1e-8, 1e-1)
    factors = [np.sqrt(damping)*identity]
    if augmented is None:
        factors.append(jacobian)
    else:
        reaction = augmented.reaction(state.data_loss)
        # Retain physical scaling when the inequality is momentarily inactive.
        curvature = max(reaction, np.sqrt(augmented.penalty))/augmented.delta
        factors.extend((np.sqrt(curvature)*jacobian, augmented.factor))
        if reaction > 0:
            factors.append((np.sqrt(augmented.penalty)/augmented.delta)*state.gradient[None, :])
    upper = np.linalg.qr(np.vstack(factors), mode="r")
    return solve_triangular(upper, identity)


def projected_descent(gradient, active_basis, preconditioner):
    # Euclidean projection of -gradient onto the linearized feasible cone.
    constraints = active_basis @ preconditioner
    norms = np.linalg.norm(constraints, axis=1)
    constraints = constraints[norms > 0] / norms[norms > 0, None]
    if not len(constraints):
        return -gradient
    try:
        weights, _ = nnls(constraints.T, gradient, maxiter=20*len(gradient))
    except RuntimeError as exc:
        raise InfeasibleGeometry("The active-set direction solve failed.") from exc
    return constraints.T @ weights-gradient


def physical_normals(problem, profile, state):
    gap = problem.lowest_base_gap+profile
    active = gap-problem.gap_floor <= ACTIVE_TOL
    return np.vstack((problem.basis[active], state.active_normals))


def initial_step(problem, profile, update):
    falling = update < 0
    if not np.any(falling):
        return 1.0
    margin = problem.lowest_base_gap+profile-problem.gap_floor
    return min(1.0, 0.995*float(np.min(margin[falling]/(-update[falling]))))


@dataclass
class EvaluationRequest:
    coefficients: np.ndarray
    profile: np.ndarray
    full_jacobian: bool = False
    max_data_loss: float = np.inf


def physics_steps(problem, start, maxiter, gtol):
    """Damped Gauss–Newton with QR, feasibility checks, and actual-reduction control."""
    alpha = start.copy()
    profile = problem.basis @ alpha
    state = yield EvaluationRequest(alpha, profile, full_jacobian=True)
    if state is None:
        raise InfeasibleGeometry("The initial geometry is infeasible.")
    history = [state.data_loss]
    damping = 1e-3
    evaluations = 1
    status = "iteration_limit"
    stationarity = np.inf
    for iteration in range(maxiter+1):
        jacobian = state.jacobian/np.sqrt(len(problem.target))
        columns = np.linalg.norm(jacobian, axis=0)
        scale = np.maximum(columns, max(1e-12, 1e-3*float(columns.max())))
        scaled_grad = state.gradient/scale
        normals = physical_normals(problem, profile, state)
        try:
            projected = (projected_descent(scaled_grad, normals, np.diag(1/scale)) if len(normals)
                         else -scaled_grad)
        except InfeasibleGeometry:
            status = "active_direction_stalled"
            stationarity = float(np.linalg.norm(scaled_grad, ord=np.inf))
            break
        stationarity = float(np.linalg.norm(projected, ord=np.inf))
        if stationarity <= gtol:
            status = "constraint_converged" if len(normals) else "gradient_converged"
            break
        if iteration == maxiter:
            break

        accepted = False
        for _ in range(8):
            damped = np.vstack((jacobian, np.diag(np.sqrt(damping)*scale)))
            upper = np.linalg.qr(damped, mode="r")
            if len(normals):
                transform = solve_triangular(upper, np.eye(len(alpha)))
                try:
                    direction = transform @ projected_descent(transform.T @ state.gradient, normals, transform)
                except InfeasibleGeometry:
                    break
            else:
                coordinate = solve_triangular(upper, -state.gradient, trans="T")
                direction = solve_triangular(upper, coordinate)
            slope = float(state.gradient @ direction)
            if not np.isfinite(slope) or slope >= 0:
                break
            step = initial_step(problem, profile, problem.basis @ direction)
            local_change = jacobian @ direction
            for _ in range(12):
                if step <= 1e-15:
                    break
                proposal = alpha+step*direction
                trial_profile = problem.basis @ proposal
                limit = state.data_loss+1e-4*step*slope
                evaluations += 1
                trial = yield EvaluationRequest(proposal, trial_profile, full_jacobian=True, max_data_loss=limit)
                if trial is not None and trial.data_loss < state.data_loss:
                    predicted = -step*slope-0.5*step**2*float(local_change @ local_change)
                    actual = state.data_loss-trial.data_loss
                    gain = actual/predicted if predicted > 0 else 0.0
                    if gain > 0.75 and step >= 0.9:
                        damping = max(1e-12, damping/3)
                    elif gain < 0.25:
                        damping = min(1e8, 4*damping)
                    alpha, profile, state = proposal, trial_profile, trial
                    history.append(state.data_loss)
                    accepted = True
                    break
                step *= 0.5
            if accepted or damping >= 1e8:
                break
            damping = min(1e8, 10*damping)
        if not accepted:
            status = "line_search_stalled"
            break
    return Fit(alpha, state, history, status, len(history)-1, evaluations, stationarity)


def fit_steps(problem, start, maxiter, gtol, *, augmented=None, observe=None):
    """Independent L-BFGS state. The caller supplies each unpenalized evaluation."""
    coefficients = start.copy()
    profile = problem.basis @ coefficients
    state = yield EvaluationRequest(coefficients, profile, full_jacobian=True)
    if state is None:
        raise InfeasibleGeometry("The initial geometry is infeasible.")
    if observe is not None:
        observe(coefficients, state)
    preconditioner = conditioning(problem, state, augmented)
    gradient = preconditioner.T @ (state.gradient if augmented is None else augmented.gradient(coefficients, state))
    value = state.data_loss if augmented is None else augmented.value(coefficients, state.data_loss)
    memory = deque(maxlen=12)
    values = [state.data_loss]
    status = "iteration_limit"
    evaluations = 1
    for iteration in range(maxiter):
        if iteration > 0 and iteration % 20 == 0:
            # Refresh the metric as the gap changes, using the same basis and coefficients.
            state = yield EvaluationRequest(coefficients, profile, full_jacobian=True)
            if state is None:
                raise InfeasibleGeometry("The current geometry failed the Jacobian refresh.")
            evaluations += 1
            preconditioner = conditioning(problem, state, augmented)
            gradient = preconditioner.T @ (state.gradient if augmented is None
                                           else augmented.gradient(coefficients, state))
            value = state.data_loss if augmented is None else augmented.value(coefficients, state.data_loss)
            memory.clear()
        if np.linalg.norm(gradient, ord=np.inf) <= gtol:
            status = "gradient_converged"
            break
        normals = physical_normals(problem, profile, state)
        if len(normals):
            # Restart along the linearized feasible cone at an active bound.
            memory.clear()
            try:
                direction = projected_descent(gradient, normals, preconditioner)
            except InfeasibleGeometry:
                status = "active_direction_stalled"
                break
            if np.linalg.norm(direction, ord=np.inf) <= gtol:
                status = "constraint_converged"
                break
        else:
            direction = direction_lbfgs(gradient, memory)
        slope = float(gradient @ direction)
        if slope >= 0 or not np.isfinite(slope):
            if len(normals):
                status = "line_search_stalled"
                break
            memory.clear()
            direction = -gradient
            slope = -float(gradient @ gradient)
        delta = preconditioner @ direction
        step_length = initial_step(problem, profile, problem.basis @ delta)
        accepted = False
        for _ in range(35):
            if step_length <= 1e-15:
                break
            proposal = coefficients + step_length*delta
            armijo_limit = value + 1e-4*step_length*slope
            limit = armijo_limit if augmented is None else augmented.max_data_loss(proposal, armijo_limit)
            if limit >= 0:
                trial_profile = problem.basis @ proposal
                evaluations += 1
                trial = yield EvaluationRequest(proposal, trial_profile, max_data_loss=np.nextafter(limit, np.inf))
                if trial is not None:
                    trial_value = (trial.data_loss if augmented is None
                                   else augmented.value(proposal, trial.data_loss))
                    if trial_value <= armijo_limit:
                        accepted = True
                        break
            step_length *= 0.5
        if not accepted:
            status = "line_search_stalled"
            break
        new_gradient = preconditioner.T @ (trial.gradient if augmented is None
                                            else augmented.gradient(proposal, trial))
        step = step_length*direction
        change = new_gradient-gradient
        curvature = float(step @ change)
        if curvature > 1e-10*np.linalg.norm(step)*np.linalg.norm(change):
            memory.append((step, change, 1.0/curvature))
        coefficients, profile, state, gradient = proposal, trial_profile, trial, new_gradient
        value = trial_value
        values.append(state.data_loss)
        if observe is not None:
            observe(coefficients, state)
    gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
    if gradient_norm <= gtol:
        status = "gradient_converged"
    return Fit(coefficients, state, values, status, len(values)-1, evaluations, gradient_norm)


def drive_numpy(problem, steps):
    """Supply evaluations for both optimization stages with the NumPy backend."""
    request = next(steps)
    while True:
        try:
            state = problem.evaluate(request.coefficients, request.profile, request.full_jacobian,
                                     max_data_loss=request.max_data_loss)
        except InfeasibleGeometry:
            state = None
        try:
            request = steps.send(state)
        except StopIteration as done:
            return done.value
