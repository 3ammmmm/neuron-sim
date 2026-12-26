"""Hybrid position and force drives in frozen Cartesian task frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class HybridResult(NamedTuple):
    task_force: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    valid: np.ndarray


def step(xpos, jacp, qvel, mass_response, frame, target_xpos, target_vel, target_force,
         position_mask, force_mask, kp, kd, timestep, force_min=-np.inf, force_max=np.inf,
         enabled=True) -> HybridResult:
    """Solve one step with world positions and world J.T (nenv, ntask, nv, 3).

    Columns of frame (nenv, ntask, 3, 3) are local axes in world coordinates.
    Velocity targets, prescribed forces, masks, gains and task outputs are local
    (nenv, ntask, 3). enabled is per task, timestep per environment. Bounds
    are generalized (nenv, nv), like qvel. These parameters broadcast. The
    symmetric PSD inverse mass batch (nenv, nv, nv) sets float32/64 precision.

    Re-read masks every call. Overlap is invalid even when disabled. Neither
    mask means free. Disabled, immobile and gainless position axes contribute
    nothing; force axes ignore gains. Free axes can still move. task_force is
    the unlimited command. Clip the combined generalized load once on driven
    movable coordinates, then recompute actual velocities without refitting.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32/64 inverse mass (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    if not nv or not np.isfinite(mass).all() or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected finite symmetric inverse mass")
    jacp = np.asarray(jacp, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if (jacp.ndim != 4 or not jacp.shape[1] or jacp.shape[0] != nenv or jacp.shape[2:] != (nv, 3)
            or qvel.shape != (nenv, nv)):
        raise ValueError("Incompatible jacp or qvel shape")
    shape = (*jacp.shape[:2], 3)

    def batch(value, dims=shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), dims)

    def mask(value, dims=shape):
        value = np.broadcast_to(value, dims)
        if not np.isin(value, [0, 1]).all():
            raise ValueError("Expected binary masks")
        return value.astype(bool, copy=False)

    position, force = mask(position_mask), mask(force_mask)
    if np.any(position & force):
        raise ValueError("Conflicting position and force modes")
    active = mask(enabled, shape[:2])[..., None]
    frame = batch(frame, (*shape, 3))
    gram = frame.swapaxes(-1, -2) @ frame
    orthogonal = np.abs(gram - np.eye(3, dtype=dtype)) <= 16 * np.finfo(dtype).eps
    if not orthogonal.all() or np.any(np.linalg.det(frame) < 0):
        raise ValueError("Expected proper orthonormal task frames")
    lower, upper = batch(force_min, qvel.shape), batch(force_max, qvel.shape)
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError("Expected ordered generalized force limits")
    dt = batch(timestep, (nenv,))
    spring, damping = batch(kp), batch(kd)
    xpos, target_xpos, target_vel, target_force = map(batch, (xpos, target_xpos, target_vel, target_force))
    values = (jacp, qvel, xpos, target_xpos, target_vel, target_force, spring, damping, dt)
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("Expected finite task data")
    if not np.all((spring >= 0) & (damping >= 0)) or not np.all(dt > 0):
        raise ValueError("Expected nonnegative gains and positive timestep")

    local = jacp @ frame
    error = ((target_xpos - xpos)[..., None, :] @ frame)[..., 0, :]
    rows = local.swapaxes(2, 3).reshape(nenv, -1, nv)
    mobility = np.sum((rows @ mass) * rows, axis=2).reshape(shape)
    prescribed = active & force & (mobility > 0)
    load = np.where(prescribed, target_force, 0)
    transpose = rows.swapaxes(1, 2)
    feedforward = transpose @ load.reshape(nenv, -1, 1)
    loaded_qvel = qvel + dt[:, None] * (mass @ feedforward)[..., 0]
    track = active & position
    feedback, _, _, _, valid = task_position_pd.step(
        0, local, loaded_qvel, mass, error, target_vel, np.where(track, spring, 0),
        np.where(track, damping, 0), dt)
    valid = valid | prescribed
    command = feedback + load
    raw = (transpose @ command.reshape(nenv, -1, 1))[..., 0]
    driven = np.any(valid[:, :, None, :] & (local != 0), axis=(1, 3))
    driven &= mass.diagonal(axis1=1, axis2=2) > 0
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    end = qvel + dt[:, None] * qacc
    velocity = (rows @ end[..., None]).reshape(shape)
    return HybridResult(command, raw, submitted, qacc, end, velocity, valid)
