"""Implicit position drives at fixed Cartesian points for one linearized step."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def step(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Return raw force, submitted force, qfrc, qacc and per-axis validity.

    mass_response is a symmetric positive semidefinite inverse mass batch
    (nenv, nv, nv); its float32/64 dtype determines computation precision.
    jacp follows _support.jac: (nenv, ntask, nv, 3). qvel is (nenv, nv).
    enabled broadcasts to (nenv, ntask), timestep is scalar or (nenv,),
    and Cartesian inputs broadcast to (nenv, ntask, 3). Both forces and
    validity have this last shape; generalized outputs match qvel.

    Hold targets and Jacobians fixed. Use end velocity for both damping and
    position prediction. Disabled, gainless or immobile axes submit zero
    regardless of bounds. Clip each component once, without refitting.
    For diagonal feedback weight D and mobility W, solve (I + D W) f = b
    in symmetric coordinates f = sqrt(D) y on the valid axes.
    """
    response = np.asarray(mass_response)
    dtype = response.dtype
    if dtype not in (np.float32, np.float64) or response.ndim != 3:
        raise ValueError("Expected a float32/64 mass response batch")
    if not np.array_equal(response, response.swapaxes(1, 2)):
        raise ValueError("Expected symmetric mass response")
    nenv, nv = response.shape[:2]
    jacp = np.asarray(jacp, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if jacp.ndim != 4 or jacp.shape[0] != nenv or jacp.shape[2:] != (nv, 3) or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible jacp or qvel shape")
    shape = (nenv, jacp.shape[1], 3)
    size = 3 * shape[1]
    enabled = np.broadcast_to(enabled, shape[:2])
    jac = np.where(enabled[..., None, None], jacp, 0).swapaxes(2, 3).reshape(nenv, size, nv)
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))[:, None]
    xpos, target_xpos, target_vel, kp, kd, force_min, force_max = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape).reshape(nenv, size)
        for value in (xpos, target_xpos, target_vel, kp, kd, force_min, force_max)
    )
    if np.any(dt <= 0) or np.any(kp < 0) or np.any(kd < 0) or np.any(force_min > force_max):
        raise ValueError("Expected positive timestep, nonnegative gains and ordered force limits")

    transpose = jac.swapaxes(1, 2)
    mobility = jac @ response @ transpose
    velocity = (jac @ qvel[..., None])[..., 0]
    feedback = kp * (target_xpos - xpos - dt * velocity) + kd * (target_vel - velocity)
    weight = dt * (kd + dt * kp)
    valid = (weight > 0) & (mobility.diagonal(axis1=1, axis2=2) > 0)

    scale = np.sqrt(np.where(valid, weight, 0))
    system = np.eye(size, dtype=dtype) + scale[:, :, None] * mobility * scale[:, None, :]
    lower, failed = _chol.factor(system)
    if np.any(failed):
        raise ValueError("Task feedback system is not positive definite")
    rhs = np.divide(feedback, scale, out=np.zeros_like(feedback), where=valid)
    raw = scale * _chol.solve(lower, rhs)
    submitted = np.where(valid, np.clip(raw, force_min, force_max), 0)
    qfrc = transpose @ submitted[..., None]
    qacc = response @ qfrc
    return raw.reshape(shape), submitted.reshape(shape), qfrc[..., 0], qacc[..., 0], valid.reshape(shape)
