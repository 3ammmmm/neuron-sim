"""External writes and the first step of the affected dynamic islands."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.island_sleep_update.reference import _components
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState


class StateWriteResult(NamedTuple):
    applied: np.ndarray
    rejected: np.ndarray
    wake: np.ndarray
    quiet_time: np.ndarray
    written: SleepState
    advanced: SleepState


def run(state: SleepState, quiet_time, dynamic, edges, valid, *, record_valid, selected,
        xpos, xquat, qvel, qacc, dt) -> StateWriteResult:
    """Apply one atomic record per (environment, body), then step only touched islands.

    selected has three bits per body: COM position, wxyz orientation, world
    linear/angular velocity. No bits means observation. Ignore disabled records
    and fixed targets. Reject a whole requested record for nonfinite selected
    data or a zero quaternion. Even a same-value write is a wake event.

    Only current valid dynamic edges carry wake. Preserve unselected physical
    fields, clear sleep history before integration, and save only fresh world
    acceleration. This is not a global time step for unrelated active bodies.
    """
    shape = state.sleeping.shape
    dtype = state.xpos.dtype
    if len(shape) != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 batched body state')
    if any(mask.shape != shape or mask.dtype != np.bool_ for mask in (state.sleeping, dynamic, record_valid)):
        raise ValueError('expected boolean (nenv, nbody) masks')
    if selected.shape != (*shape, 3) or selected.dtype != np.bool_:
        raise ValueError('expected three boolean field selectors per body')
    if (valid.ndim != 2 or valid.shape[0] != shape[0] or valid.dtype != np.bool_
            or edges.shape != (*valid.shape, 2) or edges.dtype.kind not in 'iu'):
        raise ValueError('expected integer edge pairs and boolean edge mask')
    fields = (state.xpos, state.xquat, state.qvel, state.qacc_warmstart, xpos, xquat, qvel, qacc)
    if quiet_time.shape != shape or quiet_time.dtype != dtype or any(
        field.shape != (*shape, width) or field.dtype != dtype
        for field, width in zip(fields, (3, 4, 6, 6, 3, 4, 6, 6), strict=True)
    ):
        raise ValueError('inconsistent body shape or precision')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')

    requested = dynamic & record_valid & selected.any(axis=-1)
    rejected = np.zeros(shape, bool)
    for index, value in enumerate((xpos, xquat, qvel)):
        mask = requested & selected[..., index]
        rejected[mask] |= ~np.isfinite(value[mask]).all(axis=-1)
    orientation = requested & selected[..., 1]
    rejected[orientation] |= ~(xquat[orientation] != 0).any(axis=-1)
    applied = requested & ~rejected
    connected, bad = _components(np.full(shape, -1, np.int32), dynamic, edges, valid)
    if bad.any():
        raise ValueError('enabled edge endpoint out of range')
    wake = (connected & applied[:, None, :]).any(axis=-1)

    written = SleepState(*(field.copy() for field in state))
    for index, value in enumerate((xpos, xquat, qvel)):
        mask = applied & selected[..., index]
        written[index][mask] = value[mask]
    quat_mask = applied & orientation
    quat = xquat[quat_mask]
    written.xquat[quat_mask] = _math.normalize(quat / np.max(np.abs(quat), axis=-1, keepdims=True))
    written.sleeping[wake] = False
    written.qacc_warmstart[wake] = 0

    advanced = SleepState(*(field.copy() for field in written))
    velocity = written.qvel[wake] + dt * qacc[wake]
    advanced.qvel[wake] = velocity
    advanced.qacc_warmstart[wake] = qacc[wake]
    advanced.xpos[wake] += dt * velocity[:, :3]
    axis, speed = _math.normalize_with_norm(velocity[:, 3:])
    delta = _math.axis_angle_to_quat(axis, dt * speed)
    advanced.xquat[wake] = _math.quat_mul(delta, _math.normalize(written.xquat[wake]))
    return StateWriteResult(applied, rejected, wake, np.where(wake, 0, quiet_time), written, advanced)
