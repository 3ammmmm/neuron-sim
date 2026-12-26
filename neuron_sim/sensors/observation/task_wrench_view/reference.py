"""Batch projection of point loads onto world-frame task Jacobians."""

from typing import NamedTuple

import numpy as np


class TaskWrenchView(NamedTuple):
    valid: np.ndarray
    wrench_world: np.ndarray
    task_qfrc: np.ndarray
    qfrc: np.ndarray
    task_power: np.ndarray
    generalized_power: np.ndarray


def task_wrench_view(jacp, jacr, xpos, qvel, task_ids, point, wrench, *, local=False, xmat=None, env_ids=None):
    """Return fresh full-batch arrays, without applying loads to the state.

    qvel (E,V) sets precision. As in _support.jac, jacp and jacr (E,T,V,3)
    map generalized velocities to world linear and angular velocities at
    xpos (E,T,3). Each integer task_ids (E,S) entry selects one task.
    Each slot is one external load on the system, even for repeated IDs.

    By default point (E,S,3) is a world position and wrench (E,S,6) is
    world [force, moment about point]. Where local (bool broadcast to E,S)
    is true, point is an offset from xpos and both vectors and offset use
    task axes, with xmat (E,T,3,3) mapping local columns into world axes.
    Positive power adds energy. wrench_world is about xpos, not point.

    env_ids selects unique rows (None: all). Unselected rows and IDs outside
    [0,T) are invalid and zero. valid, wrench_world, task_qfrc and task_power
    retain slot order; qfrc (E,V) and generalized_power (E,) are totals.
    """
    qvel = np.asarray(qvel)
    if qvel.ndim != 2 or qvel.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32/64 qvel (nenv, nv)")
    nenv, nv = qvel.shape
    task_ids = np.asarray(task_ids)
    if task_ids.ndim != 2 or task_ids.shape[0] != nenv or task_ids.dtype.kind not in "iu":
        raise ValueError("expected integer task_ids (nenv, nslot)")
    slots = task_ids.shape
    local = np.broadcast_to(local, slots)
    if local.dtype.kind != "b":
        raise TypeError("local must be boolean")

    def field(value, shape, name):
        array = np.asarray(value, dtype=qvel.dtype)
        if array.shape != shape:
            raise ValueError(f"expected {name} shape {shape}")
        return array

    xpos = np.asarray(xpos, dtype=qvel.dtype)
    if xpos.ndim != 3 or xpos.shape[::2] != (nenv, 3):
        raise ValueError("expected xpos (nenv, ntask, 3)")
    ntask = xpos.shape[1]
    jacp = field(jacp, (nenv, ntask, nv, 3), "jacp")
    jacr = field(jacr, jacp.shape, "jacr")
    point = field(point, (*slots, 3), "point")
    wrench = field(wrench, (*slots, 6), "wrench")
    selected = np.full(nenv, env_ids is None)
    if env_ids is not None:
        ids = np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise TypeError("env_ids must be a one-dimensional integer sequence")
        if np.any(ids < 0) or np.any(ids >= nenv):
            raise IndexError("env_ids out of range")
        if np.unique(ids).size != ids.size:
            raise ValueError("duplicate env_ids")
        selected[ids.astype(np.intp)] = True

    valid = selected[:, None] & (task_ids >= 0) & (task_ids < ntask)
    rows, cols = np.nonzero(valid)
    tasks = task_ids[rows, cols]
    offset = point[rows, cols]
    loads = wrench[rows, cols]
    force, moment = loads[:, :3], loads[:, 3:]
    rotate = local[rows, cols]
    world = ~rotate
    offset[world] -= xpos[rows[world], tasks[world]]
    if rotate.any():
        rotation = field(xmat, (nenv, ntask, 3, 3), "xmat")[rows[rotate], tasks[rotate]]
        for vector in (offset, force, moment):
            vector[rotate] = np.einsum("bij,bj->bi", rotation, vector[rotate])
    moment += np.cross(offset, force)

    linear, angular = jacp[rows, tasks], jacr[rows, tasks]
    wrench_world = np.zeros_like(wrench)
    wrench_world[rows, cols] = loads
    task_qfrc = np.zeros((*slots, nv), dtype=qvel.dtype)
    task_qfrc[rows, cols] = (linear @ force[..., None] + angular @ moment[..., None])[..., 0]
    qfrc = task_qfrc.sum(axis=1)

    velocity = qvel[rows, None, :]
    task_power = np.zeros(slots, dtype=qvel.dtype)
    task_power[rows, cols] = ((velocity @ linear)[:, 0] * force + (velocity @ angular)[:, 0] * moment).sum(axis=1)
    active = valid.any(axis=1)
    generalized_power = np.zeros(nenv, dtype=qvel.dtype)
    generalized_power[active] = (qfrc[active] * qvel[active]).sum(axis=1)
    return TaskWrenchView(valid, wrench_world, task_qfrc, qfrc, task_power, generalized_power)
