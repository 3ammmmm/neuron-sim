"""Per-environment task velocities and their DoF group contributions."""

from typing import NamedTuple

import numpy as np


class TaskVelocityView(NamedTuple):
    groups: np.ndarray
    total: np.ndarray
    remainder: np.ndarray
    bad: np.ndarray


def task_velocity_view(jacp, jacr, qvel, task_ids, group_mask, *, active=None, previous=None):
    """Select one task per row and return [linear xyz, angular xyz] velocities.

    jacp and jacr follow _support.jac (E,T,V,3); qvel (E,V) shares their
    float32/64 dtype. task_ids (E,) are zero-based integers. Boolean masks
    (G,V) or (E,G,V) define independent, possibly overlapping groups (E,G,6).
    total (E,6) counts each DoF once; remainder (E,6) uses the uncovered DoFs.

    False active bits (E,) preserve previous velocities, initially zero.
    Active rows with out-of-range ids, nonfinite selected inputs or nonfinite
    results also hold their velocities and set bad (E,) for this call only.
    """
    jacp, jacr, qvel, task_ids, group_mask = map(np.asarray, (jacp, jacr, qvel, task_ids, group_mask))
    dtype = qvel.dtype
    if qvel.ndim != 2 or dtype not in (np.float32, np.float64) or jacp.dtype != dtype or jacr.dtype != dtype:
        raise ValueError("Expected qvel (E,V) and Jacobians of the same float32/64 dtype")
    nenv, nv = qvel.shape
    if jacp.ndim != 4 or jacp.shape[0] != nenv or jacp.shape[2:] != (nv, 3) or jacr.shape != jacp.shape:
        raise ValueError("Expected jacp and jacr (E,T,V,3)")
    if task_ids.shape != (nenv,) or task_ids.dtype.kind not in 'iu':
        raise ValueError("Expected integer task_ids (E,)")
    if group_mask.ndim == 2:
        group_mask = np.broadcast_to(group_mask, (nenv, *group_mask.shape))
    if group_mask.ndim != 3 or group_mask.shape[::2] != (nenv, nv) or group_mask.dtype != bool:
        raise ValueError("Expected boolean group_mask (G,V) or (E,G,V)")
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != bool:
        raise ValueError("Expected boolean active (E,)")

    ngroup = group_mask.shape[1]
    shapes = ((nenv, ngroup, 6), (nenv, 6), (nenv, 6))
    if previous is None:
        groups, total, remainder = (np.zeros(shape, dtype) for shape in shapes)
    else:
        for field, shape in zip(previous[:3], shapes, strict=True):
            if field.shape != shape or field.dtype != dtype:
                raise ValueError("Expected previous velocities of matching shape and dtype")
        groups, total, remainder = (field.copy() for field in previous[:3])

    bad = active & ((task_ids < 0) | (task_ids >= jacp.shape[1]))
    rows = np.flatnonzero(active & ~bad)
    tasks = task_ids[rows]
    jac = np.concatenate((jacp[rows, tasks], jacr[rows, tasks]), axis=-1)
    masks = group_mask[rows]
    with np.errstate(invalid="ignore", over="ignore"):
        terms = jac * qvel[rows, :, None]
        full = terms.sum(axis=1)
        rest = terms.sum(axis=1, where=~masks.any(axis=1)[..., None])
        parts = np.empty((rows.size, ngroup, 6), dtype)
        for group in range(ngroup):
            parts[:, group] = terms.sum(axis=1, where=masks[:, group, :, None])

    valid = np.isfinite(full).all(axis=1) & np.isfinite(rest).all(axis=1) & np.isfinite(parts).all(axis=(1, 2))
    bad[rows] = ~valid
    dest = rows[valid]
    groups[dest], total[dest], remainder[dest] = parts[valid], full[valid], rest[valid]
    return TaskVelocityView(groups, total, remainder, bad)
