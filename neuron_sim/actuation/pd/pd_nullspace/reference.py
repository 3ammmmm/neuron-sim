"""Hierarchical implicit PD for a frozen task Jacobian and scalar joints."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def _factor(matrix):
    lower, failed = _chol.factor(matrix)
    if np.any(failed):
        raise ValueError("Expected positive definite free inertia and feedback systems")
    return lower


def _apply(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _constrained_acceleration(effective, jac, feedback, nfree):
    """Solve H a + J.T lambda = feedback, J a = 0 in the free coordinates.

    Modified Gram-Schmidt in the inverse H metric removes dependent rows.
    Discard residual directions of relative squared norm <= 16 eps. Duplicate
    rows still contribute independently to the primary implicit feedback.
    """
    lower = _factor(effective)
    acceleration = _chol.solve(lower, feedback)
    rows = jac.copy()
    response = _chol.solve(lower, jac.swapaxes(1, 2)).swapaxes(1, 2)
    cutoff = 16 * np.finfo(jac.dtype).eps * np.sum(rows * response, axis=2)
    rank = np.zeros_like(nfree)
    for index in range(jac.shape[1]):
        row = rows[:, index]
        direction = response[:, index]
        pivot = np.sum(row * direction, axis=1)
        keep = (pivot > cutoff[:, index]) & (rank < nfree)
        rank += keep
        inverse = np.divide(1, pivot, out=np.zeros_like(pivot), where=keep)
        acceleration -= direction * (inverse * np.sum(row * acceleration, axis=1))[:, None]
        tail = rows[:, index + 1:]
        weight = _apply(tail, direction) * inverse[:, None]
        tail -= weight[..., None] * row[:, None, :]
        response[:, index + 1:] -= weight[..., None] * direction[:, None, :]
    return np.where((rank < nfree)[:, None], acceleration, 0)


def step(inertia, jac, xpos, qpos, qvel, target_xpos, target_vel, kp, kd, ref_qpos, posture_kp, posture_kd,
         timestep, force_min=-np.inf, force_max=np.inf, fixed=False):
    """Return task force, primary and secondary qfrc, submitted qfrc, delta_qvel, valid.

    inertia (nenv, nv, nv) sets float32/64 precision; jac is (nenv, ntask, nv).
    Task inputs, task force and valid have shape (nenv, ntask), joint quantities
    (nenv, nv). Vector inputs broadcast; timestep is scalar or per environment.
    Fixed joints have zero velocity and force. The free mass block must be SPD.
    Rows without gains or free motion neither drive nor constrain posture.

    Both PD laws predict position with end velocity; reference velocity for
    posture is zero. For mass M and joint feedback p at the combined end state,
    secondary force is M a = p - J.T lambda with J a = 0, i.e. the mass-weighted
    force projection. Clip the sum once, without refitting. An undriven system
    submits zero even for limits excluding zero. Clipping can change task motion.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3:
        raise ValueError("Expected float32/64 inertia batch")
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected symmetric inertia")
    nenv, nv = inertia.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    if jac.ndim != 3 or jac.shape[::2] != (nenv, nv):
        raise ValueError("Expected jac of shape (nenv, ntask, nv)")
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))[:, None]
    xpos, target_xpos, target_vel, kp, kd = (
        np.broadcast_to(np.asarray(value, dtype=dtype), jac.shape[:2])
        for value in (xpos, target_xpos, target_vel, kp, kd)
    )
    qpos, qvel, ref_qpos, posture_kp, posture_kd, force_min, force_max = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nv))
        for value in (qpos, qvel, ref_qpos, posture_kp, posture_kd, force_min, force_max)
    )
    if np.any(dt <= 0) or np.any(force_min > force_max):
        raise ValueError("Expected positive timestep and ordered limits")
    if any(np.any(gain < 0) for gain in (kp, kd, posture_kp, posture_kd)):
        raise ValueError("Expected nonnegative gains")

    free = ~np.broadcast_to(np.asarray(fixed, dtype=bool), (nenv, nv))
    identity = np.eye(nv, dtype=dtype)
    mass = np.where(free[:, :, None] & free[:, None, :], inertia, identity)
    lower = _factor(mass)
    valid = ((kp > 0) | (kd > 0)) & np.any(free[:, None, :] & (jac != 0), axis=2)
    jac = np.where(valid[..., None] & free[:, None, :], jac, 0)
    transpose = jac.swapaxes(1, 2)
    velocity = _apply(jac, qvel)
    drive = np.where(valid, kp * (target_xpos - xpos - dt * velocity) + kd * (target_vel - velocity), 0)
    weight = dt * (kd + dt * kp)
    system = mass + transpose @ (weight[..., None] * jac)
    primary_acc = _chol.solve(_factor(system), _apply(transpose, drive))
    task_force = drive - weight * _apply(jac, primary_acc)
    primary = _apply(transpose, task_force)

    damping = posture_kd + dt * posture_kp
    posture = posture_kp * (ref_qpos - qpos) - damping * (qvel + dt * primary_acc)
    effective = mass + identity * (dt * damping)[:, :, None]
    secondary_acc = _constrained_acceleration(effective, jac, np.where(free, posture, 0), free.sum(axis=1))
    secondary = _apply(mass, secondary_acc)
    active = valid.any(axis=1) | np.any(free & (damping > 0), axis=1)
    submitted = np.where(free & active[:, None], np.clip(primary + secondary, force_min, force_max), 0)
    delta_qvel = _chol.solve(lower, dt * submitted)
    return task_force, primary, secondary, submitted, delta_qvel, valid
