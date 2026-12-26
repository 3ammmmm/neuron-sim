"""Rebuild batched sleep islands from the current undirected graph."""

from typing import NamedTuple

import numpy as np


class SleepRemap(NamedTuple):
    nisland: np.ndarray
    body_island: np.ndarray
    members: np.ndarray
    quiet_time: np.ndarray
    island_time: np.ndarray
    asleep: np.ndarray
    wake: np.ndarray


def run(body_island, quiet_time, asleep, edges, valid, wake) -> SleepRemap:
    """Remap without advancing time. Body columns are persistent identities.

    Old labels (nenv, nbody) are metadata, never links or timer indices.
    Only valid slots in edges (nenv, nedge, 2) connect bodies this frame.
    Number components from zero by least body index. members[env, island,
    body] and island_time[env, island] have nbody island slots, padded with
    False and zero. island_time is the minimum of the retained body timers.

    An explicit source or a mixture of sleepers and awake bodies wakes and
    resets the whole current component. Otherwise retain each body's timer
    and sleep bit, including on splits and all-sleeping merges.
    """
    if body_island.ndim != 2 or body_island.dtype.kind != 'i':
        raise ValueError('expected signed integer (nenv, nbody) labels')
    nenv, nbody = body_island.shape
    if any(field.shape != body_island.shape for field in (quiet_time, asleep, wake)):
        raise ValueError('inconsistent body shapes')
    if quiet_time.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 timers')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2):
        raise ValueError('expected edge pairs and matching validity mask')
    if any(mask.dtype != np.bool_ for mask in (asleep, valid, wake)) or edges.dtype.kind not in 'iu':
        raise ValueError('expected boolean masks and integer endpoints')

    env, slot = np.nonzero(valid)
    left, right = edges[env, slot].T
    if np.any((left < 0) | (left >= nbody) | (right < 0) | (right >= nbody)):
        raise ValueError('enabled edge endpoint out of range')
    bodies = np.arange(nbody, dtype=np.int32)
    roots = np.broadcast_to(bodies, body_island.shape).copy()
    for _ in range(nbody - 1):
        smaller = np.minimum(roots[env, left], roots[env, right])
        np.minimum.at(roots, (env, left), smaller)
        np.minimum.at(roots, (env, right), smaller)

    first = roots == bodies
    numbers = np.cumsum(first, axis=1, dtype=np.int32) - 1
    labels = np.take_along_axis(numbers, roots, axis=1)
    members = labels[:, None, :] == bodies[None, :, None]

    def any_member(mask):
        return (members & mask[:, None, :]).any(axis=2)

    reset = any_member(wake) | (any_member(asleep) & any_member(~asleep))
    propagated = np.take_along_axis(reset, labels, axis=1)
    inherited = np.where(propagated, 0, quiet_time)
    timers = np.broadcast_to(inherited[:, None, :], members.shape)
    minimum = np.min(timers, axis=2, where=members, initial=np.inf)
    island_time = np.where(members.any(axis=2), minimum, 0)
    return SleepRemap(first.sum(axis=1, dtype=np.int32), labels, members, inherited,
                      island_time, asleep & ~propagated, propagated)
