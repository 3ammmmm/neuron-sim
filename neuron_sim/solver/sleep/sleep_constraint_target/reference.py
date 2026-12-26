"""Wake current islands on changes to identity-keyed constraint targets."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.sleep_island_remap import reference as sleep_island_remap


class ConstraintTargets(NamedTuple):
    constraint_id: np.ndarray
    body: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    enabled: np.ndarray


class TargetWake(NamedTuple):
    history: ConstraintTargets
    changed: np.ndarray
    removed: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    resumed: np.ndarray
    body_island: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


def _live(records, env, nbody):
    slots = np.flatnonzero(records.enabled[env])
    ids = records.constraint_id[env, slots]
    if (ids < 0).any() or np.unique(ids).size != slots.size:
        raise ValueError('expected unique nonnegative enabled constraint IDs per environment')
    pairs = records.body[env, slots]
    if ((pairs < -1) | (pairs >= nbody)).any():
        raise ValueError('constraint endpoint out of range')
    if not all(np.isfinite(field[env, slots]).all() for field in (records.position, records.velocity)):
        raise ValueError('expected finite enabled targets')
    return slots, ids


def run(current, history, body_island, quiet_time, asleep, edges, valid, *, selected=True) -> TargetWake:
    """Compare and commit fixed-capacity ConstraintTargets without advancing time.

    Each (env, slot) is one scalar constraint row with a persistent ID and
    ordered body pair (-1 denotes a fixed end). enabled is effective validity:
    padding and disabled rows are absent, with arbitrary ignored payload.
    Seed history with all rows disabled. Feed the returned history back as is.

    changed indexes new or modified current rows; removed indexes vanished
    history rows. Rebinding wakes both old and new endpoints. Only edges
    marked valid connect dynamic bodies, as in sleep_island_remap.run.
    Unselected environments retain history and body state without events.
    """
    if body_island.ndim != 2 or body_island.shape != quiet_time.shape or asleep.shape != body_island.shape:
        raise ValueError('expected matching body fields')
    nenv, nbody = body_island.shape
    if valid.ndim != 2 or len(valid) != nenv or valid.dtype != np.bool_:
        raise ValueError('expected boolean edge mask per environment')
    selected = np.broadcast_to(selected, (nenv,))
    shape = current.enabled.shape
    if selected.dtype != np.bool_ or len(shape) != 2 or shape[0] != nenv:
        raise ValueError('expected boolean selection and batched constraint slots')
    if any(old.shape != new.shape or old.dtype != new.dtype for old, new in zip(history, current, strict=True)):
        raise ValueError('history must match current layout and precision')
    if (current.enabled.dtype != np.bool_ or current.constraint_id.shape != shape
            or current.constraint_id.dtype.kind not in 'iu' or current.body.shape != (*shape, 2)
            or current.body.dtype.kind != 'i'):
        raise ValueError('expected integer IDs, signed body pairs and boolean enabled mask')
    if any(field.shape != shape or field.dtype != quiet_time.dtype for field in (current.position, current.velocity)):
        raise ValueError('expected scalar targets in timer precision')

    changed = selected[:, None] & current.enabled
    removed = selected[:, None] & history.enabled
    source = np.zeros(asleep.shape, bool)
    for env in np.flatnonzero(selected):
        now, ids = _live(current, env, nbody)
        before, old_ids = _live(history, env, nbody)
        _, new_index, old_index = np.intersect1d(ids, old_ids, assume_unique=True, return_indices=True)
        new, old = now[new_index], before[old_index]
        rebound = (current.body[env, new] != history.body[env, old]).any(axis=1)
        changed[env, new] = (rebound | (current.position[env, new] != history.position[env, old])
                             | (current.velocity[env, new] != history.velocity[env, old]))
        removed[env, old] = False
        endpoints = np.concatenate((current.body[env, changed[env]], history.body[env, removed[env]],
                                    history.body[env, old[rebound]]))
        source[env, endpoints[endpoints >= 0]] = True

    islands = sleep_island_remap.run(body_island, quiet_time, asleep, edges, valid & selected[:, None], source)
    committed = ConstraintTargets(*(field.copy() for field in history))
    for dest, field in zip(committed, current, strict=True):
        dest[selected] = field[selected]
    labels = np.where(selected[:, None], islands.body_island, body_island)
    return TargetWake(committed, changed, removed, source, islands.wake, asleep & islands.wake,
                      labels, islands.quiet_time, islands.asleep)
