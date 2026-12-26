"""Reset sleep history at an episode boundary."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.sleep_island_remap import reference as sleep_island_remap
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState


class ResetHistory(NamedTuple):
    body_island: np.ndarray
    affected: np.ndarray
    quiet_time: np.ndarray
    wake: np.ndarray
    state: SleepState


def run(state: SleepState, target: SleepState, body_island, quiet_time, wake, edges, valid,
        *, env_reset, body_reset, frozen) -> ResetHistory:
    """Commit reset targets without advancing the simulation clock.

    env_reset and frozen are (nenv,) masks; frozen rows keep even their old
    labels. Other masks, labels and timers are (nenv, nbody). Only directly
    selected bodies take target pose and velocity, never target caches.
    Reset invalidation spans both old islands (negative labels are singletons)
    and current components, but only valid current edges define new labels.
    Wake is stored history, not a new event. Mixed current components also
    resume from sleep per sleep_island_remap, independently of reset scope.
    """
    if body_island.ndim != 2 or body_island.dtype.kind != 'i':
        raise ValueError('expected signed integer body labels')
    shape = body_island.shape
    for mask in (env_reset, frozen):
        if mask.shape != shape[:1] or mask.dtype != np.bool_:
            raise ValueError('expected boolean environment masks')
    for mask in (body_reset, wake, state.sleeping, target.sleeping):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError('expected boolean body masks')
    for snapshot in (state, target):
        for field, width in zip(snapshot[:4], (3, 4, 6, 6), strict=True):
            if field.shape != (*shape, width) or field.dtype != quiet_time.dtype:
                raise ValueError('inconsistent state shape or precision')
    if valid.ndim != 2 or valid.shape[0] != shape[0] or valid.dtype != np.bool_:
        raise ValueError('expected boolean edge mask')

    live = ~frozen[:, None]
    selected = live & (env_reset[:, None] | body_reset)
    current = sleep_island_remap.run(body_island, quiet_time, state.sleeping, edges,
                                     valid & live, np.zeros_like(wake))
    labels = np.where(live, current.body_island, body_island)
    linked = (body_island[:, :, None] == body_island[:, None, :]) & (body_island[:, :, None] >= 0)
    linked |= labels[:, :, None] == labels[:, None, :]
    affected = selected.copy()
    for _ in range(shape[1] - 1):
        expanded = (linked & affected[:, None, :]).any(axis=2)
        if np.array_equal(expanded, affected):
            break
        affected = expanded

    clear = affected | current.wake
    xpos = np.where(selected[..., None], target.xpos, state.xpos)
    xquat = np.where(selected[..., None], target.xquat, state.xquat)
    qvel = np.where((clear & state.sleeping)[..., None], 0, state.qvel)
    qvel[selected] = target.qvel[selected]
    warmstart = np.where(clear[..., None], 0, state.qacc_warmstart)
    committed = SleepState(xpos, xquat, qvel, warmstart, state.sleeping & ~clear)
    return ResetHistory(labels, affected, np.where(clear, 0, quiet_time), wake & ~clear, committed)
