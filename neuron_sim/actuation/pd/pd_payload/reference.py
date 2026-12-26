"""Implicit joint PD with a rigid tool at a frozen task frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.pd_inverse_feedforward import reference as pd_inverse_feedforward


class PayloadResult(NamedTuple):
    added_inertia: np.ndarray
    qfrc_gravity: np.ndarray
    feedforward_force: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qpos_error: np.ndarray
    qvel_error: np.ndarray
    qacc_error: np.ndarray


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, *, jac, xmat, gravity,
         tool_id, body_mass, body_ipos, body_inertia, qfrc_bias=0, qfrc_applied=0, target_qacc=0,
         feedforward=False, force_min=-np.inf, force_max=np.inf, enabled=True, passive=False) -> PayloadResult:
    """Use bare SPD inertia (E,nv,nv) and bare bias each step, never accumulated loads.

    tool_id (E,) selects one shared tool at step start; -1 detaches, and
    zero mass means no payload. Switching tools preserves input qpos/qvel
    without an impact impulse. Tables (T,), (T,3), (T,3,3) hold mass, local
    COM offset and central inertia in tool axes. xmat maps these axes to
    world. jac (E,nv,6) stores world J.T at the mounting origin, linear first.
    Rotation and world gravity can be shared or batched. No J-dot or spin bias.

    M_total qacc = qfrc_actuator + qfrc_applied + qfrc_gravity - qfrc_bias.
    Optional inverse feedforward uses the same loaded mass and net bias.
    Clip once; errors are target minus actual post-limit end state as in
    pd_inverse_feedforward. Only added_inertia is matrix-valued.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError('Expected float32/64 inertia batch (E,nv,nv)')
    nenv, nv = inertia.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    if jac.shape != (nenv, nv, 6):
        raise ValueError('Expected jac (E,nv,6)')
    mass = np.asarray(body_mass, dtype=dtype)
    com = np.asarray(body_ipos, dtype=dtype)
    central = np.asarray(body_inertia, dtype=dtype)
    if mass.ndim != 1 or com.shape != (mass.size, 3) or central.shape != (mass.size, 3, 3):
        raise ValueError('Expected matching tool tables')
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError('Expected finite nonnegative tool mass')
    ids = np.broadcast_to(np.asarray(tool_id), (nenv,))
    if ids.dtype.kind not in 'iu' or np.any(ids < -1) or np.any(ids >= mass.size):
        raise ValueError('Expected tool indices or -1')

    rows = np.flatnonzero(ids != -1)
    rows = rows[mass[ids[rows]] > 0]
    tools = ids[rows]
    rotation = np.broadcast_to(np.asarray(xmat, dtype=dtype), (nenv, 3, 3))[rows]
    gravity = np.broadcast_to(np.asarray(gravity, dtype=dtype), (nenv, 3))[rows]
    offset = (rotation @ com[tools, :, None])[..., 0]
    world = rotation @ central[tools] @ rotation.swapaxes(1, 2)
    angular = jac[rows, :, 3:]
    linear = jac[rows, :, :3] + np.cross(angular, offset[:, None, :])
    weighted = mass[tools, None, None] * linear
    projected = weighted @ linear.swapaxes(1, 2) + angular @ world @ angular.swapaxes(1, 2)
    added = np.zeros_like(inertia)
    added[rows] = (projected + projected.swapaxes(1, 2)) * 0.5
    weight = np.zeros((nenv, nv), dtype=dtype)
    weight[rows] = (weighted @ gravity[..., None])[..., 0]
    bias = np.asarray(qfrc_bias, dtype=dtype) - weight
    result = pd_inverse_feedforward.step(
        inertia + added, bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd, timestep,
        force_min, force_max, enabled, passive, feedforward, qfrc_applied,
    )
    return PayloadResult(added, weight, *result)
