"""Scheduled world wrenches at moving body-local points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class DisturbanceHistory(NamedTuple):
    user: np.ndarray
    disturbance: np.ndarray


def disturbance_event(step, start, stop, body_id, local_pos, force, torque, xpos, xquat, xipos,
                      xfrc_applied, history=None, *, reset_ids=()):
    """Return (xfrc_applied, active, history) without modifying inputs.

    Integer step (E,) selects [start, stop) in (E, N) event tables. World
    body 0 and out-of-range targets are inactive. Event vectors (E, N, 3)
    specify a body-local point, world force and world free torque. Body
    poses (E, B, 3/4) use unit wxyz quaternions; xipos is the world COM.

    Feed back the previous (E, B, 6) total (force then COM torque) and
    history. Changes to that total are additive user edits. Keep the user
    baseline separately so even a large transient cannot erase a small load.
    Reset rows supply fresh user loads and schedules, with no previous total.
    """
    nenv, nbody, width = xfrc_applied.shape
    dtype = xfrc_applied.dtype
    if width != 6 or dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 six-vectors")
    if body_id.ndim != 2 or body_id.shape[0] != nenv or step.shape != (nenv,):
        raise ValueError("expected one step and one event row per environment")
    if start.shape != body_id.shape or stop.shape != body_id.shape or any(
        field.dtype.kind not in "iu" for field in (step, start, stop, body_id)
    ):
        raise ValueError("expected integer steps, intervals and body ids")
    for field, shape in ((local_pos, body_id.shape + (3,)), (force, body_id.shape + (3,)),
                         (torque, body_id.shape + (3,)), (xpos, (nenv, nbody, 3)),
                         (xquat, (nenv, nbody, 4)), (xipos, (nenv, nbody, 3))):
        if field.shape != shape or field.dtype != dtype:
            raise ValueError("inconsistent event or pose shape or precision")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("expected a vector of reset indices")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset index outside batch")

    user = xfrc_applied.copy()
    if history is not None:
        if any(field.shape != user.shape or field.dtype != dtype for field in history):
            raise ValueError("history must match xfrc_applied")
        keep = np.ones(nenv, dtype=bool)
        keep[ids.astype(np.intp)] = False
        carried = keep[:, None, None] & (history.disturbance != 0)
        previous = history.user[carried]
        edits = user[carried] - (previous + history.disturbance[carried])
        user[carried] = previous + edits

    active = (start <= step[:, None]) & (step[:, None] < stop) & (body_id > 0) & (body_id < nbody)
    rows, slots = np.nonzero(active)
    target = rows, body_id[rows, slots]
    arm = (xpos[target] - xipos[target]) + _math.rotate(local_pos[active], xquat[target])
    applied = force[active]
    moment = torque[active] + np.cross(arm, applied)
    disturbance = np.zeros_like(user)
    np.add.at(disturbance, target, np.concatenate((applied, moment), axis=-1))
    return user + disturbance, active, DisturbanceHistory(user, disturbance)
