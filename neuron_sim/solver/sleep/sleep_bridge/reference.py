"""Join current base islands for the sleep decision, without advancing time."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.island_sleep_update.reference import _components


class SleepBridge(NamedTuple):
    nisland: np.ndarray
    body_island: np.ndarray
    members: np.ndarray
    island_time: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray
    active: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray


def run(body_island, dynamic, quiet_time, asleep, edges, valid, wake, *, reset=None) -> SleepBridge:
    """Overlay valid undirected body pairs (env, slot, 2) on this frame's base labels.

    Body fields are (env, body). Equal nonnegative labels link dynamic bodies;
    -1 is unassigned. Fixed bodies are excluded. Supply fresh base labels and
    all live bridges each frame; carry only quiet_time and asleep forward.
    Joint slots are ordered by least body index and padded to body capacity.

    An external wake (e.g. sleep_excitation.wake) or a sleeping/awake merge
    clears the joint clock. Otherwise share the minimum inherited time.
    first_awake selects only bodies leaving sleep. reset (env,) starts the
    selected environments awake at zero without emitting a transition.
    """
    if body_island.ndim != 2 or body_island.dtype.kind != 'i':
        raise ValueError('expected signed integer (env, body) labels')
    nenv, nbody = body_island.shape
    if reset is None:
        reset = np.zeros(nenv, bool)
    if any(field.shape != body_island.shape for field in (dynamic, quiet_time, asleep, wake)):
        raise ValueError('inconsistent body shapes')
    if quiet_time.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 timers')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs and matching validity mask')
    if reset.shape != (nenv,) or any(mask.dtype != np.bool_ for mask in (dynamic, asleep, valid, wake, reset)):
        raise ValueError('expected boolean masks with one reset bit per environment')

    connected, bad = _components(body_island, dynamic, edges, valid)
    if bad.any():
        raise ValueError('enabled endpoint out of range')
    bodies = np.arange(nbody, dtype=np.int32)
    roots = np.min(np.where(connected, bodies, nbody), axis=2, initial=nbody)
    first = roots == bodies
    numbers = np.cumsum(first, axis=1, dtype=np.int32) - 1
    labels = np.take_along_axis(numbers, np.where(dynamic, roots, 0), axis=1)
    labels[~dynamic] = -1
    members = labels[:, None, :] == bodies[None, :, None]

    def any_member(mask):
        return (connected & mask[:, None, :]).any(axis=2)

    mixed = any_member(asleep) & any_member(~asleep)
    propagated = (mixed | any_member(wake)) & ~reset[:, None]
    sleeping = dynamic & asleep & ~propagated & ~reset[:, None]
    timers = np.where(propagated | reset[:, None], 0, quiet_time)
    minimum = np.min(np.where(members, timers[:, None, :], np.inf), axis=2, initial=np.inf)
    island_time = np.where(members.any(axis=2), minimum, 0)
    shared = np.where(dynamic, np.take_along_axis(island_time, labels, axis=1), 0)
    return SleepBridge(first.sum(axis=1, dtype=np.int32), labels, members, island_time, shared,
                       sleeping, dynamic & ~sleeping, propagated, asleep & propagated)
