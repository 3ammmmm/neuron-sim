"""Conservative remeshing of an ordered cable paid out at its high-arc end."""

from typing import NamedTuple

import numpy as np


class Material(NamedTuple):
    reference_length: np.ndarray
    mass: np.ndarray
    momentum: np.ndarray
    plastic_stretch: np.ndarray
    internal_extension: np.ndarray


class CableMesh(NamedTuple):
    arc: np.ndarray
    node_id: np.ndarray
    fixed: np.ndarray
    next_id: np.ndarray
    material: Material


class CableRemesh(NamedTuple):
    mesh: CableMesh
    edges: np.ndarray
    node_valid: np.ndarray
    edge_valid: np.ndarray
    overflow: np.ndarray
    blocked: np.ndarray
    created: np.ndarray
    removed: np.ndarray
    incoming: Material
    outgoing: Material


def _pack(material, shape, dtype):
    fields = []
    for name, value in zip(Material._fields, material, strict=True):
        array = np.asarray(value, dtype=dtype)
        if name == 'momentum':
            fields.append(np.broadcast_to(array, (*shape, 3)))
        else:
            fields.append(np.broadcast_to(array, shape)[..., None])
    return np.concatenate(fields, axis=-1)


def _unpack(values):
    return Material(values[..., 0], values[..., 1], values[..., 2:5], values[..., 5], values[..., 6])


def _integrate(old, totals, left, right):
    first, last = np.searchsorted(old, [left, right])
    if first and old[first] != left:
        first -= 1
    if last == first + 1 and old[first] == left and old[last] == right:
        return totals[first]
    bounds = old[first:last + 1]
    overlap = np.minimum(bounds[1:], right) - np.maximum(bounds[:-1], left)
    return ((overlap / np.diff(bounds))[:, None] * totals[first:last]).sum(axis=0)


def run(mesh: CableMesh, length, spacing, feed: Material) -> CableRemesh:
    """Remesh each row independently. Pass the returned mesh to the next frame.

    arc, node_id and fixed have shape (nenv, capacity). IDs are nonnegative,
    unique per row; -1 skips a slot. Active arcs increase strictly from zero.
    Each edge joins successive active nodes and uses its left slot in arrays
    of width capacity-1. Material stores extensive edge totals (momentum has
    a trailing XYZ axis); feed stores totals per unit of newly exposed arc.
    Both histories are lengths. next_id is a per-row monotone high water mark.

    length and spacing broadcast to (nenv,). Keep all fixed arcs and add the
    origin-based spacing grid and exact tip. Equal arcs retain their IDs.
    created (new slots) and removed (old slots) record IDs, -1 for no event:
    interior insertions/deletions split/merge, others pay out/reel in.
    Overflow or crossing an anchor leaves the entire row uncommitted.
    """
    arc = mesh.arc.copy()
    if arc.ndim != 2 or not arc.shape[1] or arc.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32/float64 arc with at least one node slot')
    count, capacity = arc.shape
    if (mesh.node_id.shape != arc.shape or mesh.fixed.shape != arc.shape or mesh.next_id.shape != (count,)
            or mesh.node_id.dtype.kind != 'i' or mesh.next_id.dtype.kind != 'i' or mesh.fixed.dtype != bool):
        raise ValueError('expected signed node and counter arrays and boolean fixed mask')
    ids = mesh.node_id.astype(np.int64)
    counter = mesh.next_id.astype(np.int64)
    fixed = mesh.fixed.copy()
    length = np.broadcast_to(np.asarray(length, dtype=arc.dtype), (count,))
    spacing = np.broadcast_to(np.asarray(spacing, dtype=arc.dtype), (count,))
    if not np.all(np.isfinite(length) & (length >= 0) & np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('expected finite nonnegative length and positive spacing')
    totals = _pack(mesh.material, (count, capacity - 1), arc.dtype)
    supply = _pack(feed, (count,), arc.dtype)
    incoming = np.zeros_like(supply)
    outgoing = np.zeros_like(supply)
    created = np.full_like(ids, -1)
    removed = np.full_like(ids, -1)
    overflow = np.zeros(count, bool)
    blocked = np.zeros(count, bool)
    edges = np.full((count, capacity - 1, 2), -1, np.int32)
    for env, (tip, step) in enumerate(zip(length, spacing, strict=True)):
        slots = np.flatnonzero(ids[env] >= 0)
        old = arc[env, slots]
        keys = ids[env, slots]
        anchors = arc[env, fixed[env]]
        source = totals[env, slots[:-1]]
        if (not slots.size or old[0] != 0 or not np.isfinite(old).all() or np.any(np.diff(old) <= 0)
                or np.any(ids[env] < -1) or np.any(fixed[env] & (ids[env] < 0))
                or np.unique(keys).size != keys.size or counter[env] <= keys.max()):
            raise ValueError('invalid arc, anchor or identity')
        for values in (source, supply[env]):
            if not np.isfinite(values).all() or np.any(values[..., [0, 1, 5, 6]] < 0):
                raise ValueError('invalid material')
        blocked[env] = np.any(anchors > tip)
        grid = np.arange(capacity, dtype=arc.dtype) * step
        target = np.unique(np.concatenate((grid[grid < tip], anchors, length[env:env + 1])))
        overflow[env] = target.size > capacity
        if blocked[env] or overflow[env]:
            edges[env, slots[:-1]] = np.column_stack((slots[:-1], slots[1:]))
            continue

        size = target.size
        _, retained, claimed = np.intersect1d(old, target, assume_unique=True, return_indices=True)
        fresh = np.ones(size, bool)
        fresh[claimed] = False
        stop = int(counter[env]) + int(fresh.sum())
        if stop > np.iinfo(np.int64).max:
            raise OverflowError('node identity exhausted')
        removed[env, slots] = keys
        removed[env, slots[retained]] = -1
        created[env, :size][fresh] = np.arange(counter[env], stop, dtype=np.int64)
        ids[env] = created[env]
        ids[env, claimed] = keys[retained]
        counter[env] = stop
        arc[env] = 0
        arc[env, :size] = target
        fixed[env] = False
        fixed[env, :size] = np.isin(target, anchors)
        indices = np.arange(size - 1, dtype=np.int32)
        edges[env, :size - 1] = np.column_stack((indices, indices + 1))

        totals[env] = 0
        if tip < old[-1]:
            outgoing[env] = _integrate(old, source, tip, old[-1])
        elif tip > old[-1]:
            incoming[env] = supply[env] * (tip - old[-1])
        for edge, (left, right) in enumerate(zip(target[:-1], target[1:], strict=True)):
            if left < old[-1]:
                totals[env, edge] = _integrate(old, source, left, min(right, old[-1]))
            if right > old[-1]:
                totals[env, edge] += supply[env] * (right - max(left, old[-1]))

    result = CableMesh(arc, ids, fixed, counter, _unpack(totals))
    return CableRemesh(result, edges, ids >= 0, edges[..., 0] >= 0, overflow, blocked,
                       created, removed, _unpack(incoming), _unpack(outgoing))
