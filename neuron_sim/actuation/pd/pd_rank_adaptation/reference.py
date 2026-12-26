"""Rank-adaptive implicit PD for stacked scalar tasks."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class RankResult(NamedTuple):
    response: np.ndarray
    spectrum: np.ndarray
    valid: np.ndarray
    rank: np.ndarray
    projector: np.ndarray
    damping: np.ndarray
    reachable: np.ndarray
    unreachable: np.ndarray
    unlimited_feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    end_error: np.ndarray
    feedback: np.ndarray


def _apply(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def step(inertia, jac, xpos, qvel, target_xpos, target_vel, kp, kd, timestep, *,
         cutoff, damping_start, extra_damping, force_min=-np.inf, force_max=np.inf):
    """Freeze J (nenv, ntask, nv) and SPD inertia (nenv, nv, nv) for one step.

    Inertia sets float32/64 precision. Positions and target velocity broadcast
    to (nenv, ntask), qvel and bounds to (nenv, nv). Gains, step size and
    policy parameters are scalar or (nenv,). Bounds must admit zero drive.

    Keep eigenvalues s of J M^-1 J.T strictly above cutoff. Spectrum and valid
    are descending, omitting structural zeros beyond min(ntask, nv). Projector
    and damping are task matrices, independent of the choice of modal basis.
    Retained modes use d = kd + extra_damping * max(0, (damping_start - s) /
    (damping_start - cutoff)); rejected modes get neither spring nor damper.

    reachable and unreachable split the nominal request kp*(error-h*Jv) +
    kd*(target_vel-Jv) before adaptive damping. Solve the retained PD law at
    end velocity, clip the summed joint load once, then report actual end_error
    (including lost directions) and feedback without submitting a second time.
    """
    mass = np.asarray(inertia)
    dtype = mass.dtype
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32/64 inertia (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    if jac.ndim != 3 or jac.shape[::2] != (nenv, nv) or not nv or not jac.shape[1]:
        raise ValueError("Expected nonempty jac (nenv, ntask, nv)")

    def batch(value, *shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *shape))

    xpos, target_xpos, target_vel = (batch(value, jac.shape[1]) for value in (xpos, target_xpos, target_vel))
    qvel, lower, upper = (batch(value, nv) for value in (qvel, force_min, force_max))
    kp, kd, dt, cutoff, start, extra = (batch(value)[:, None] for value in
                                        (kp, kd, timestep, cutoff, damping_start, extra_damping))
    values = (mass, jac, xpos, target_xpos, target_vel, qvel, kp, kd, dt, cutoff, start, extra)
    if not all(np.isfinite(value).all() for value in values) or not np.all((lower <= 0) & (upper >= 0)):
        raise ValueError("Expected finite inputs and force intervals containing zero")
    if np.any((dt <= 0) | (cutoff <= 0) | (start <= cutoff) | (kp < 0) | (kd < 0) | (extra < 0)):
        raise ValueError("Expected positive timestep, 0 < cutoff < damping_start and nonnegative gains")
    if not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected symmetric inertia")
    factor, failed = _chol.factor(mass)
    if np.any(failed):
        raise ValueError("Expected positive definite inertia")

    transpose = jac.swapaxes(1, 2)
    whitened = np.linalg.solve(factor, transpose).swapaxes(1, 2)
    response = whitened @ whitened.swapaxes(1, 2)
    basis, singular, _ = np.linalg.svd(whitened, full_matrices=False)
    spectrum = singular * singular
    valid = spectrum > cutoff
    modes = np.where(valid[:, None, :], basis, 0)
    inverse = modes.swapaxes(1, 2)
    projector = modes @ inverse
    gain = kd + extra * np.clip((start - spectrum) / (start - cutoff), 0, 1)
    damping = (modes * gain[:, None, :]) @ inverse

    error = target_xpos - xpos
    initial = _apply(jac, qvel)
    predicted = error - dt * initial
    slip = target_vel - initial
    request = kp * predicted + kd * slip
    reachable = _apply(projector, request)
    drive = kp * _apply(inverse, predicted) + gain * _apply(inverse, slip)
    unlimited = _apply(modes, drive / (1 + dt * (gain + dt * kp) * spectrum))
    raw = _apply(transpose, unlimited)
    submitted = np.clip(raw, lower, upper)
    qacc = _chol.solve(factor, submitted)
    end = qvel + dt * qacc
    velocity = _apply(jac, end)
    end_error = error - dt * velocity
    feedback = kp * _apply(projector, end_error) + _apply(damping, target_vel - velocity)
    return RankResult(response, spectrum, valid, valid.sum(axis=1), projector, damping, reachable,
                      request - reachable, unlimited, raw, submitted, qacc, end, velocity, end_error, feedback)
