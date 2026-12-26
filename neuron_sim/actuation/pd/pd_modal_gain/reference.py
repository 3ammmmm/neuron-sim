"""Directional inertia and implicit modal drives for a frozen task Jacobian."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class ModalResult(NamedTuple):
    response: np.ndarray
    effective_inertia: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    modal_force: np.ndarray
    feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    xpos: np.ndarray
    valid: np.ndarray


def step(xpos, jac, qvel, mass_response, target_xpos, target_vel, basis, frequency_hz,
         damping_ratio, timestep, force_min=-np.inf, force_max=np.inf, enabled=True) -> ModalResult:
    """Tune each mode in isolation, then solve all end-state feedback jointly.

    jac stores J.T (nenv, nv, ntask); symmetric PSD mass_response (nenv, nv, nv)
    sets float32/64 precision. Independent columns of basis B (ntask, nmode),
    optionally batched, map modal forces to task forces; coordinates are B.T x.
    For W = J M^-1 J.T, mode b sees inertia 1/(b.T W b). Frequencies are
    uncoupled natural frequencies (exact for W-orthogonal modes). kp and kd
    are task matrices. Immobile modes report zero inertia; these, disabled
    modes and zero frequencies contribute neither gain nor force.

    Task vectors, modal parameters and generalized bounds broadcast over their
    respective axes and environments. dt is scalar or (nenv,). Clip J.T feedback
    once on driven DOFs only. End velocities and position use the submitted force.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or dtype not in (np.float32, np.float64) or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected a symmetric float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    basis = np.asarray(basis, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if jac.ndim != 3 or jac.shape[:2] != (nenv, nv) or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible jac or qvel shape")
    ntask = jac.shape[2]
    if basis.ndim not in (2, 3) or basis.shape[-2] != ntask or basis.shape[-1] > ntask:
        raise ValueError("Expected task-space mode columns")
    nmode = basis.shape[-1]
    basis = np.broadcast_to(basis, (nenv, ntask, nmode))

    def batch(value, width):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, width))

    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))[:, None]
    frequency, ratio = batch(frequency_hz, nmode), batch(damping_ratio, nmode)
    lower, upper = batch(force_min, nv), batch(force_max, nv)
    if np.any(dt <= 0) or np.any(frequency < 0) or np.any(ratio < 0) or np.any(lower > upper):
        raise ValueError("Expected positive dt, nonnegative frequency and damping, and ordered limits")

    transpose = jac.swapaxes(1, 2)
    response = transpose @ mass @ jac
    directions = jac @ basis
    mobility = directions.swapaxes(1, 2) @ mass @ directions
    diagonal = mobility.diagonal(axis1=1, axis2=2)
    inertia = np.divide(1, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0)
    valid = np.asarray(enabled, dtype=bool) & (diagonal > 0) & (frequency > 0)
    omega = np.where(valid, 2 * np.pi * frequency, 0)
    spring = inertia * omega**2
    damping = 2 * inertia * ratio * omega
    project = basis.swapaxes(1, 2)
    kp = (basis * spring[:, None, :]) @ project
    kd = (basis * damping[:, None, :]) @ project

    position = batch(xpos, ntask)
    velocity = (transpose @ qvel[..., None])[..., 0]
    error = batch(target_xpos, ntask) - position - dt * velocity
    speed_error = batch(target_vel, ntask) - velocity
    bias = spring * (project @ error[..., None])[..., 0] + damping * (project @ speed_error[..., None])[..., 0]
    scale = np.sqrt(dt * (damping + dt * spring))
    system = np.eye(nmode, dtype=dtype) + scale[:, :, None] * mobility * scale[:, None, :]
    factor, failed = _chol.factor(system)
    if np.any(failed):
        raise ValueError("Modal feedback system is not positive definite")
    rhs = np.divide(bias, scale, out=np.zeros_like(bias), where=valid)
    modal_force = scale * _chol.solve(factor, rhs)
    feedback = basis @ modal_force[..., None]
    raw = (jac @ feedback)[..., 0]
    driven = np.any((directions != 0) & valid[:, None, :], axis=2)
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    end = qvel + dt * qacc
    velocity = (transpose @ end[..., None])[..., 0]
    return ModalResult(response, inertia, kp, kd, modal_force, feedback[..., 0], raw, submitted,
                       qacc, end, velocity, position + dt * velocity, valid)
