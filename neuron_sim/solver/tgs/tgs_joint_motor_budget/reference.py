"""Fixed-count TGS velocity drives on linear generalized coordinates."""

from typing import NamedTuple

import numpy as np


class JointMotorStep(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    target: np.ndarray
    impulse: np.ndarray
    limit_impulse: np.ndarray
    active: np.ndarray
    no_response: np.ndarray


def run(qpos, qvel, inv_mass, jacobian, target_pos, target_speed, kp, kd, max_force, limits,
        timestep, substeps, iterations) -> JointMotorStep:
    """Advance (env, dof) states with fixed inverse mass and (env, motor, dof) rows.

    Motor parameters broadcast to (env, motor), limits add a lower/upper axis.
    Histories add a substep axis before the optional lower/upper axis. At entry
    target = target_speed + kp*(target_pos - J qpos) - kd*J qvel; active marks
    reached stops, including a roundoff band of four eps at coordinate scale.
    Each scan solves motor/stop pairs in row order. Both target and resulting
    speed are projected to land inside
    the limits in one substep. Later rows can perturb earlier rows.

    impulse is the signed step total P, bounded by +/-B = +/-max_force*dt.
    Available changes are [-B-P, B-P], including up to 2B on reversal. At a
    stop only inward substep drive is allowed. Release restores that interval,
    not a fresh budget. Signed stop reaction is local to the substep and free
    of motor cost. Nonpositive response rows report zero impulses.
    """
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer substeps and iterations')
    dtype = qpos.dtype
    if dtype not in (np.float32, np.float64) or qvel.dtype != dtype or qpos.shape != qvel.shape:
        raise ValueError('expected matching float32 or float64 states')
    nenv, ndof = qpos.shape
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    duration = dt / dtype.type(substeps)
    jacobian = np.asarray(jacobian, dtype=dtype)
    shape = (nenv, jacobian.shape[-2])
    jacobian = np.broadcast_to(jacobian, (*shape, ndof))
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), (nenv, ndof, ndof))
    target_pos, target_speed, kp, kd, max_force = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (target_pos, target_speed, kp, kd, max_force)
    )
    limits = np.broadcast_to(np.asarray(limits, dtype=dtype), (*shape, 2))
    if np.any(~(max_force >= 0)) or np.any(~(limits[..., 0] <= limits[..., 1])):
        raise ValueError('expected nonnegative force and ordered limits')

    push = np.einsum('eij,erj->eri', inv_mass, jacobian)
    response = np.sum(jacobian * push, axis=-1)
    live = response > 0
    budget = max_force * dt
    total = np.zeros(shape, dtype=dtype)
    qpos, qvel = qpos.copy(), qvel.copy()
    history = []
    for _ in range(substeps):
        position = np.einsum('eri,ei->er', jacobian, qpos)
        speed = np.einsum('eri,ei->er', jacobian, qvel)
        target = target_speed + kp * (target_pos - position) - kd * speed
        margin = 4 * np.finfo(dtype).eps * (1 + np.abs(position))
        lower = position - limits[..., 0] <= margin
        upper = limits[..., 1] - position <= margin
        minimum = np.where(lower, total, -budget)
        maximum = np.where(upper, total, budget)
        slow = (limits[..., 0] - position) / duration
        fast = (limits[..., 1] - position) / duration
        goal = np.clip(target, slow, fast)
        stop = np.zeros_like(total)
        for _ in range(iterations):
            for row in range(shape[1]):
                mass = response[:, row]
                axial = np.sum(jacobian[:, row] * qvel, axis=-1)
                free = axial - mass * stop[:, row]
                correction = np.divide(goal[:, row] - free, mass, out=np.zeros_like(free), where=live[:, row])
                motor = np.clip(total[:, row] + correction, minimum[:, row], maximum[:, row])
                delta = motor - total[:, row]
                driven = free + mass * delta
                bounded = np.clip(driven, slow[:, row], fast[:, row])
                reaction = np.divide(bounded - driven, mass, out=np.zeros_like(free), where=live[:, row])
                change = delta + (reaction - stop[:, row])
                qvel += push[:, row] * change[:, None]
                total[:, row] = motor
                stop[:, row] = reaction
        history.append((target, total.copy(), stop, np.stack((lower, upper), axis=-1)))
        qpos += duration * qvel
    traces = (np.stack(values, axis=2) for values in zip(*history, strict=True))
    return JointMotorStep(qpos, qvel, *traces, ~live)
