"""Batch contact lifetimes from compacted contact records, without collision queries."""

from typing import NamedTuple

import numpy as np


class PairEvent(NamedTuple):
    generation: int
    geom: tuple[int, int]
    phase: str
    duration: np.floating
    normal_impulse: np.floating
    cumulative_impulse: np.floating


class ContactFrame(NamedTuple):
    generation: tuple[int, ...]
    dtype: np.dtype
    events: tuple[tuple[PairEvent, ...], ...]


def contact_pair_events(contact_geom, ncon, normal_impulse, generation, dt, previous=None) -> ContactFrame:
    """Advance one frame, passing the returned snapshot back as previous.

    Rows are stable environment IDs. Only the first ncon slots of each
    (environment, slot, 2) geometry array and matching impulses are valid.
    Increasing generation closes old contacts under their old identity.
    Events are ordered by generation then canonical pair within each row.
    Start/stay include this step's dt; end keeps the last totals for one
    frame and contributes zero impulse. Impulses are already time-integrated.
    """
    geom, counts, impulses, generations = map(np.asarray, (contact_geom, ncon, normal_impulse, generation))
    if geom.ndim != 3 or geom.shape[2] != 2 or geom.dtype.kind not in 'iu':
        raise ValueError('contact_geom must be an integer (nenv, slots, 2) array')
    nenv, slots = geom.shape[:2]
    for vector in (counts, generations):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or np.any(vector < 0):
            raise ValueError('ncon and generation must be nonnegative integer vectors')
    if np.any(counts > slots):
        raise ValueError('ncon exceeds contact capacity')
    dtype = impulses.dtype
    if impulses.shape != (nenv, slots) or dtype not in (np.float32, np.float64):
        raise ValueError('normal_impulse must be float32 or float64 with one value per slot')
    step = np.asarray(dt)
    if step.ndim or step.dtype.kind not in 'iuf':
        raise ValueError('dt must be a real scalar')
    step = dtype.type(step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError('dt must be finite and positive')
    if previous is not None and (previous.dtype != dtype or len(previous.events) != nenv):
        raise ValueError('batch size and precision must match the previous frame')

    rows = []
    for env, count in enumerate(counts):
        epoch = int(generations[env])
        if previous is not None and epoch < previous.generation[env]:
            raise ValueError('generation cannot go backwards')
        pairs = np.sort(geom[env, :count], axis=1)
        values = impulses[env, :count]
        if np.any(pairs < 0) or np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError('expected distinct nonnegative geometry IDs')
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('expected finite nonnegative normal impulses')
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        totals = np.zeros(len(unique), dtype=dtype)
        np.add.at(totals, inverse.ravel(), values)

        prior = () if previous is None else previous.events[env]
        active = {(event.generation, event.geom): event for event in prior if event.phase != 'end'}
        events = []
        for pair, impulse in zip(unique, totals, strict=True):
            key = (int(pair[0]), int(pair[1]))
            old = active.pop((epoch, key), None)
            if old is None:
                events.append(PairEvent(epoch, key, 'start', step, impulse, impulse))
            else:
                events.append(PairEvent(epoch, key, 'stay', old.duration + step, impulse,
                                        old.cumulative_impulse + impulse))
        for old in active.values():
            events.append(old._replace(phase='end', normal_impulse=dtype.type(0)))
        rows.append(tuple(sorted(events)))
    return ContactFrame(tuple(map(int, generations)), dtype, tuple(rows))
