"""Implicit joint drives with homogeneous constraints on velocity changes."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def step(mass_response, efc_J, qpos_error, qvel_error, qvel, kp, kd, timestep):
    """Return delta_qvel, actuator_force, qfrc_constraint and efc_J @ delta_qvel.

    mass_response is SPD inverse mass (nenv, nv, nv), float32 or float64.
    efc_J is (nenv, nrow, nv). Errors are fixed targets minus current state;
    both feedback terms use end velocity, including for the position advance.
    Joint inputs broadcast to (nenv, nv), timestep is scalar or (nenv,).
    Outputs match the joint shape except for the (nenv, nrow) residual.

    For mass_response = L L.T, retain singular directions of J L above
    eps * max(nrow, nv) * sigma_max as constraints. Redundant rows impose
    no extra restriction; return the unique generalized reaction, not row
    multipliers. Full rank holds velocity fixed and cancels the entire drive.
    No rows means zero reaction. Existing velocity drift is not corrected.
    """
    response = np.asarray(mass_response)
    dtype = response.dtype
    if dtype not in (np.float32, np.float64) or response.ndim != 3:
        raise ValueError("Expected a float32/64 mass response batch")
    if not np.array_equal(response, response.swapaxes(1, 2)) or not np.isfinite(response).all():
        raise ValueError("Expected finite symmetric mass response")
    if np.any(response.diagonal(axis1=1, axis2=2) <= 0):
        raise ValueError("Expected positive definite mass response")
    lower, failed = _chol.factor(response)
    if np.any(failed):
        raise ValueError("Expected positive definite mass response")
    nenv, nv = response.shape[:2]
    jac = np.asarray(efc_J, dtype=dtype)
    if jac.ndim != 3 or jac.shape[0] != nenv or jac.shape[2] != nv:
        raise ValueError("Expected efc_J of shape (nenv, nrow, nv)")
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))[:, None]
    qpos_error, qvel_error, qvel, kp, kd = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nv))
        for value in (qpos_error, qvel_error, qvel, kp, kd)
    )
    if np.any(dt <= 0) or np.any(kp < 0) or np.any(kd < 0):
        raise ValueError("Expected positive timestep and nonnegative gains")

    nrow = jac.shape[1]
    _, singular, right = np.linalg.svd(jac @ lower, full_matrices=nrow < nv)
    cutoff = np.finfo(dtype).eps * max(nrow, nv) * singular[:, :1]
    rank = np.sum(singular > cutoff, axis=1)
    free = np.arange(nv) >= rank[:, None]
    basis = lower @ (right * free[..., None]).swapaxes(1, 2)

    feedback = kp * (qpos_error - dt * qvel) + kd * qvel_error
    weight = dt * (kd + dt * kp)
    transpose = basis.swapaxes(1, 2)
    system = np.eye(nv, dtype=dtype) + transpose @ (weight[..., None] * basis)
    factor, failed = _chol.factor(system)
    if np.any(failed):
        raise ValueError("Expected positive definite free feedback system")
    reduced = _chol.solve(factor, transpose @ feedback[..., None])
    qacc = (basis @ reduced)[..., 0]
    delta_qvel = dt * qacc
    actuator_force = feedback - weight * qacc
    reaction = np.where(rank[:, None] == 0, 0, _chol.solve(lower, qacc) - actuator_force)
    residual = (jac @ delta_qvel[..., None])[..., 0]
    return delta_qvel, actuator_force, reaction, residual
