"""Prepare sleeping rigid bodies for a change in world gravity."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.island_sleep_update import reference as island_sleep_update
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit


class GravityChange(NamedTuple):
    previous_load: np.ndarray
    load: np.ndarray
    delta_load: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray
    quiet_time: np.ndarray
    state: sleep_commit.SleepState


def run(state, quiet_time, body_island, edges, valid, mass, previous_gravity, gravity, *,
        previous_enabled=True, enabled=True, fixed=False, selected=None) -> GravityChange:
    """Compare two (env, 3) fields before solving, without advancing time.

    Mass and boolean switches broadcast to (env, body); use (env, 1) for
    field switches. Unselected environments retain the previous load and
    all state. Fixed and zero-mass bodies neither respond nor relay wake.
    Current nonnegative island labels and valid undirected edges form the
    graph; use -1 labels for edges alone. Mixed islands also wake on merge.

    Any component change in the applied load resets the whole island's
    timers and solver seeds. Only first_awake bodies lose stale velocity.
    Apply load, not delta_load, in the subsequent dynamics step.
    """
    shape = state.sleeping.shape
    dtype = state.xpos.dtype
    if len(shape) != 2 or state.sleeping.dtype != np.bool_ or dtype not in (np.float32, np.float64):
        raise ValueError('expected boolean sleep masks and float32 or float64 state')
    nenv, nbody = shape
    for field, tail in ((state.xpos, (3,)), (state.xquat, (4,)), (state.qvel, (6,)),
                        (state.qacc_warmstart, (6,)), (quiet_time, ())):
        if field.shape != shape + tail or field.dtype != dtype:
            raise ValueError('inconsistent body state')
    if body_island.shape != shape or body_island.dtype.kind != 'i' or np.any(body_island < -1):
        raise ValueError('expected signed body labels >= -1')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2):
        raise ValueError('expected edge pairs and matching validity mask')
    if valid.dtype != np.bool_ or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges and boolean validity')
    if selected is None:
        selected = np.ones(nenv, bool)
    if selected.shape != (nenv,) or selected.dtype != np.bool_:
        raise ValueError('expected boolean environment selection')
    fixed, previous_enabled, enabled = (np.broadcast_to(mask, shape) for mask in (fixed, previous_enabled, enabled))
    if any(mask.dtype != np.bool_ for mask in (fixed, previous_enabled, enabled)):
        raise ValueError('expected boolean body masks')
    mass = np.broadcast_to(mass, shape)
    if mass.dtype != dtype or not np.all(np.isfinite(mass) & (mass >= 0)):
        raise ValueError('expected matching finite nonnegative mass')
    dynamic = ~fixed & (mass > 0)

    def loads(field, switch):
        if field.shape != (nenv, 3) or field.dtype != dtype:
            raise ValueError('expected matching gravity vectors')
        result = np.zeros((nenv, nbody, 3), dtype)
        np.multiply(mass[..., None], field[:, None, :], out=result, where=(dynamic & switch)[..., None])
        return result

    previous = loads(previous_gravity, previous_enabled)
    current = loads(gravity, enabled & selected[:, None])
    current[~selected] = previous[~selected]
    if not (np.isfinite(previous).all() and np.isfinite(current).all()):
        raise ValueError('nonfinite gravity load')
    source = (current != previous).any(axis=-1)
    connected, invalid = island_sleep_update._components(body_island, dynamic, edges, valid & selected[:, None])
    if invalid.any():
        raise ValueError('enabled edge endpoint out of range')
    mixed = state.sleeping[:, :, None] != state.sleeping[:, None, :]
    wake = selected[:, None] & (connected & (source[:, None, :] | mixed)).any(axis=2)
    first = wake & state.sleeping
    updated = sleep_commit.SleepState(state.xpos.copy(), state.xquat.copy(),
                                      np.where(first[..., None], 0, state.qvel),
                                      np.where(wake[..., None], 0, state.qacc_warmstart),
                                      state.sleeping & ~wake)
    return GravityChange(previous, current, current - previous, source, wake, first,
                         np.where(wake, 0, quiet_time), updated)
