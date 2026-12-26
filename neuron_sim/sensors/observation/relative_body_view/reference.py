"""Batch snapshots of body origins and orientations in moving frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class RelativeBodyView(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    linvel: np.ndarray
    angvel: np.ndarray
    valid: np.ndarray


def relative_body_view(xpos, xquat, linvel, angvel, reference_ids, target_ids) -> RelativeBodyView:
    """Return independent local snapshots, preserving environment and slot order.

    World-frame positions, body-origin linear velocities (not raw cvel) and
    angular velocities are (E, B, 3); unit body-to-world quaternions are
    (E, B, 4) in wxyz order. All four arrays share float32 or float64 dtype.
    Integer reference_ids (E,) use -1 for the stationary world; target_ids
    (E, S) use -1 for padding. Otherwise IDs index [0, B), including body 0.

    pos, linvel (time derivative of pos) and relative angvel are (E, S, 3)
    in reference axes. quat (E, S, 4) maps target to reference axes, retaining
    the sign of conjugate(reference) * target. valid (E, S) is boolean.
    Padding and self return zero vectors and identity rotation; self is valid.
    """
    xpos, xquat, linvel, angvel = map(np.asarray, (xpos, xquat, linvel, angvel))
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or linvel.shape != xpos.shape or angvel.shape != xpos.shape:
        raise ValueError("xpos, linvel and angvel must have shape (E, B, 3)")
    nenv, nbody = xpos.shape[:2]
    if xquat.shape != (nenv, nbody, 4):
        raise ValueError("xquat must have shape (E, B, 4)")
    if xpos.dtype not in (np.float32, np.float64) or not xpos.dtype == xquat.dtype == linvel.dtype == angvel.dtype:
        raise ValueError("body states must share float32 or float64 dtype")
    reference_ids, target_ids = np.asarray(reference_ids), np.asarray(target_ids)
    if reference_ids.shape != (nenv,) or target_ids.ndim != 2 or target_ids.shape[0] != nenv:
        raise ValueError("expected reference_ids (E,) and target_ids (E, S)")
    for ids in (reference_ids, target_ids):
        if ids.dtype.kind not in "iu":
            raise ValueError("body IDs must be integers")
        if np.any(ids < -1) or np.any(ids >= nbody):
            raise IndexError("body ID outside [-1, B)")

    valid = target_ids != -1
    pos = np.zeros((*valid.shape, 3), dtype=xpos.dtype)
    quat = np.zeros((*valid.shape, 4), dtype=xpos.dtype)
    quat[..., 0] = 1
    linear, angular = np.zeros_like(pos), np.zeros_like(pos)
    world = reference_ids[:, None] == -1
    rows, slots = np.nonzero(valid & world)
    targets = rows, target_ids[rows, slots]
    pos[rows, slots], quat[rows, slots] = xpos[targets], xquat[targets]
    linear[rows, slots], angular[rows, slots] = linvel[targets], angvel[targets]

    rows, slots = np.nonzero(valid & ~world & (target_ids != reference_ids[:, None]))
    refs = rows, reference_ids[rows]
    targets = rows, target_ids[rows, slots]
    inverse = _math.quat_inv(xquat[refs])
    offset = xpos[targets] - xpos[refs]
    transport = np.cross(angvel[refs], offset)
    pos[rows, slots] = _math.rotate(offset, inverse)
    quat[rows, slots] = _math.quat_mul(inverse, xquat[targets])
    linear[rows, slots] = _math.rotate(linvel[targets] - linvel[refs] - transport, inverse)
    angular[rows, slots] = _math.rotate(angvel[targets] - angvel[refs], inverse)
    return RelativeBodyView(pos, quat, linear, angular, valid)
