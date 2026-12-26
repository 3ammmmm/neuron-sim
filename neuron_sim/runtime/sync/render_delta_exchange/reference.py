"""Lossless, fixed-capacity exchange for external render instance buffers."""

from typing import NamedTuple

import numpy as np


class Snapshot(NamedTuple):
    instance_id: np.ndarray
    fields: dict[str, np.ndarray]


class Record(NamedTuple):
    env: int
    slot: int
    instance_id: int


class Move(NamedTuple):
    env: int
    source: int
    destination: int
    instance_id: int


class Update(NamedTuple):
    field: str
    env: int
    start: int
    stop: int
    payload: np.ndarray


class Delta(NamedTuple):
    removed: tuple[Record, ...]
    moved: tuple[Move, ...]
    added: tuple[Record, ...]
    updates: tuple[Update, ...]


def snapshot(instance_id, fields, *, slot=None) -> Snapshot:
    """Copy (E,S) signed IDs and (E,S,...) fields into external slot order.

    IDs are unique per environment except -1 (empty, all fields zeroed).
    By default column index is the external slot. Optional (E,S) slot maps
    active input rows to distinct destinations in the same capacity S.
    """
    if instance_id.ndim != 2 or instance_id.dtype.kind != 'i' or np.any(instance_id < -1):
        raise ValueError('expected signed (E,S) instance_id >= -1')
    shape = instance_id.shape
    active = instance_id >= 0
    for row in instance_id:
        ids = row[row >= 0]
        if len(np.unique(ids)) != len(ids):
            raise ValueError('duplicate instance_id')
    env, column = np.nonzero(active)
    if slot is not None:
        if slot.shape != shape or slot.dtype.kind not in 'iu':
            raise ValueError('expected integer (E,S) slot')
        column = slot[active]
        if np.any(column < 0) or np.any(column >= shape[1]):
            raise ValueError('external slot out of bounds')
    result = np.full(shape, -1, instance_id.dtype)
    result[env, column] = instance_id[active]
    if np.count_nonzero(result >= 0) != len(env):
        raise ValueError('duplicate external slot')
    buffers = {}
    for name, values in fields.items():
        if not isinstance(name, str) or values.shape[:2] != shape or values.dtype.kind not in 'biuf':
            raise ValueError('expected named numeric or boolean (E,S,...) fields')
        buffers[name] = np.zeros(values.shape, values.dtype)
        buffers[name][env, column] = values[active]
    return Snapshot(result, buffers)


def _slots(row):
    return {int(identity): index for index, identity in enumerate(row) if identity >= 0}


def render_delta_exchange(previous: Snapshot, current: Snapshot, reset=False) -> Delta:
    """Diff two snapshots with identical layout. Reset (E,) breaks ID history.

    Additions receive every field; moves retain the old record by identity.
    Each update replaces one field at a maximal half-open run of destination
    slots within one environment. Compare bytes, including signed zero and NaNs.
    """
    before, after = previous.instance_id, current.instance_id
    if (before.shape != after.shape or before.dtype != after.dtype or previous.fields.keys() != current.fields.keys()
            or any(old.shape != current.fields[name].shape or old.dtype != current.fields[name].dtype
                   for name, old in previous.fields.items())):
        raise ValueError('snapshot layout changed')
    reset = np.broadcast_to(np.asarray(reset, bool), (len(after),))
    removed, moved, added, updates = [], [], [], []
    for env in range(len(after)):
        old, new = _slots(before[env]), _slots(after[env])
        for identity, source in old.items():
            if reset[env] or identity not in new:
                removed.append(Record(env, source, identity))
        history = np.full(after.shape[1], -1, np.intp)
        for identity, dest in new.items():
            source = -1 if reset[env] else old.get(identity, -1)
            history[dest] = source
            if source < 0:
                added.append(Record(env, dest, identity))
            elif source != dest:
                moved.append(Move(env, source, dest, identity))
        matched = np.flatnonzero(history >= 0)
        fresh = (after[env] >= 0) & (history < 0)
        for name, values in current.fields.items():
            dirty = fresh.copy()
            if matched.size:
                prior = previous.fields[name][env, history[matched]]
                now = values[env, matched]
                unequal = prior.view(np.uint8) != now.view(np.uint8)
                dirty[matched] = unequal.reshape(len(matched), -1).any(axis=1)
            edges = np.flatnonzero(np.diff(dirty, prepend=False, append=False))
            for start, stop in edges.reshape(-1, 2):
                updates.append(Update(name, env, int(start), int(stop), values[env, start:stop].copy()))
    return Delta(tuple(removed), tuple(moved), tuple(added), tuple(updates))


def replay(previous: Snapshot, delta: Delta) -> Snapshot:
    """Apply a delta to its base without mutating the base or payloads."""
    ids = previous.instance_id.copy()
    fields = {name: values.copy() for name, values in previous.fields.items()}
    for env, slot, _ in delta.removed:
        ids[env, slot] = -1
        for values in fields.values():
            values[env, slot] = 0
    for move in delta.moved:
        ids[move.env, move.source] = -1
        for values in fields.values():
            values[move.env, move.source] = 0
    for env, source, dest, identity in delta.moved:
        ids[env, dest] = identity
        for name, values in fields.items():
            values[env, dest] = previous.fields[name][env, source]
    for env, slot, identity in delta.added:
        ids[env, slot] = identity
    for name, env, start, stop, payload in delta.updates:
        fields[name][env, start:stop] = payload
    return Snapshot(ids, fields)
