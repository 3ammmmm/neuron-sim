"""Finite thermal resistance between cable arcs and PBD material points."""

from typing import NamedTuple

import numpy as np


class Nodes(NamedTuple):
    temperature: np.ndarray
    capacity: np.ndarray
    fixed: np.ndarray


class Side(NamedTuple):
    temperature: np.ndarray
    heat: np.ndarray
    fixed_heat: np.ndarray


class CablePbdHeat(NamedTuple):
    coverage: np.ndarray
    length: np.ndarray
    endpoint_weights: np.ndarray
    cable_temperature: np.ndarray
    pbd_temperature: np.ndarray
    heat: np.ndarray
    cable: Side
    pbd: Side


def _settle(nodes, indices, contributions):
    heat = np.zeros_like(nodes.temperature)
    np.add.at(heat, (slice(None), indices), contributions)
    temperature = nodes.temperature.copy()
    moving = ~nodes.fixed & (heat != 0)
    temperature[moving] += heat[moving] / nodes.capacity[moving]
    return Side(temperature, heat, np.where(nodes.fixed, -heat, 0))


def run(position, edges, cable: Nodes, pbd: Nodes, faces, intervals, weights, resistance, dt,
        *, edge_valid=True, contact_valid=True) -> CablePbdHeat:
    """Advance one explicit step from simultaneous samples of both (E,N) node sets.

    Ordered directed edges (S,2) follow a single path through position (E,N,3).
    Each face (C,3) has an arc interval (E,C,2) measured from the path start
    in current length units, and barycentric weights (E,C,3). Inactive edges
    occupy arc length but do not conduct. Overlapping contacts act in parallel.
    Coverage (E,C,S) is in length units; endpoint_weights (E,C,S,2) sum to
    one per covered contact. Zero coverage zeros both samples and transfer.

    Conductance is length / resistance (E,C). Positive contact heat flows
    to PBD. Side heat is inward before the fixed-temperature reservoir adds
    fixed_heat. Free nodes require positive capacity. dt broadcasts to (E,).
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or position.ndim != 3 or position.shape[2] != 3:
        raise ValueError('expected float32 or float64 positions (E,N,3)')
    if position.shape[:2] != cable.temperature.shape or not np.isfinite(position).all():
        raise ValueError('expected finite positions for all cable nodes')
    count = len(position)
    for nodes, indices, width in ((cable, edges, 2), (pbd, faces, 3)):
        temp, capacity, fixed = nodes
        if temp.ndim != 2 or len(temp) != count or temp.shape != capacity.shape or temp.shape != fixed.shape:
            raise ValueError('expected (E,N) nodal arrays')
        if temp.dtype != dtype or capacity.dtype != dtype or fixed.dtype != np.bool_:
            raise TypeError('expected node data in position precision and boolean fixed masks')
        if not np.isfinite(temp).all() or not np.isfinite(capacity).all() or np.any(capacity < 0) or np.any(
                (capacity == 0) & ~fixed):
            raise ValueError('expected finite temperatures and positive free capacities')
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError('expected integer edges (S,2) and faces (C,3)')
        if np.any(indices < 0) or np.any(indices >= temp.shape[1]):
            raise IndexError('node index out of bounds')
    if np.any(edges[:-1, 1] != edges[1:, 0]):
        raise ValueError('expected a continuous directed cable path')

    shape = (count, len(faces))
    enabled = np.broadcast_to(contact_valid, shape)
    edge_valid = np.broadcast_to(edge_valid, (count, len(edges)))
    if enabled.dtype != np.bool_ or edge_valid.dtype != np.bool_:
        raise TypeError('expected boolean validity masks')
    if intervals.shape != (*shape, 2) or weights.shape != (*shape, 3):
        raise ValueError('expected per-contact intervals and barycentric weights')
    if intervals.dtype != dtype or weights.dtype != dtype:
        raise TypeError('expected intervals and weights in position precision')
    resistance = np.broadcast_to(np.asarray(resistance, dtype=dtype), shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (count,))
    selected = resistance[enabled]
    if not np.all(np.isfinite(dt) & (dt >= 0)) or not np.all(np.isfinite(selected) & (selected > 0)):
        raise ValueError('expected finite nonnegative dt and finite positive resistance')
    bary = weights[enabled]
    if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(-1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('invalid barycentric weights')
    if not np.isfinite(intervals[enabled]).all():
        raise ValueError('expected finite intervals')

    delta = position[:, edges[:, 1]] - position[:, edges[:, 0]]
    size = np.linalg.norm(delta, axis=-1)
    arc = np.pad(size.cumsum(axis=1), ((0, 0), (1, 0)))
    lower, upper = np.sort(np.where(enabled[..., None], intervals, 0), axis=-1).transpose(2, 0, 1)
    left = np.maximum(lower[..., None], arc[:, None, :-1])
    right = np.minimum(upper[..., None], arc[:, None, 1:])
    coverage = np.where(edge_valid[:, None], np.maximum(right - left, 0), 0)
    length = coverage.sum(axis=-1)
    active = length > 0
    fraction = coverage / np.where(active, length, 1)[..., None]
    midpoint = np.where(coverage > 0, left - arc[:, None, :-1] + coverage / 2, 0)
    span = np.diff(arc, axis=1)
    ratio = midpoint / np.where(span > 0, span, 1)[:, None]
    endpoint_weights = fraction[..., None] * np.stack((1 - ratio, ratio), axis=-1)
    material = np.where(active[..., None], weights, 0)
    corners = pbd.temperature[:, faces]
    origin = corners[..., 0]
    pbd_temp = np.where(active, origin + (material * (corners - origin[..., None])).sum(axis=-1), 0)
    endpoints = cable.temperature[:, None, edges]
    cable_temp = (endpoint_weights * endpoints).sum(axis=(-2, -1))
    difference = endpoints - pbd_temp[..., None, None]
    gap = (endpoint_weights * difference).sum(axis=(-2, -1))
    heat = dt[:, None] * length / np.where(active, resistance, 1) * gap
    cable_side = _settle(cable, edges, -(heat[..., None, None] * endpoint_weights).sum(axis=1))
    pbd_side = _settle(pbd, faces, heat[..., None] * material)
    return CablePbdHeat(coverage, length, endpoint_weights, cable_temp, pbd_temp, heat, cable_side, pbd_side)
