"""Shared material quadrature for cable intervals paired with surface traces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_cable_heat',
    ('fem_position', 'cable_position', 'fem_temperature', 'fem_capacity', 'cable_temperature',
     'cable_capacity', 'conductivity', 'dt', 'active', 'fem_fixed', 'cable_fixed'),
    ('valid', 'length', 'fem_point_temperature', 'cable_point_temperature', 'heat_rate', 'exchange_heat',
     'fem_heat', 'cable_heat', 'fem_fixed_heat', 'cable_fixed_heat', 'boundary_heat',
     'fem_temperature', 'cable_temperature'),
)


class Quadrature(NamedTuple):
    nnode: int
    nlink: int
    link: np.ndarray
    faces: np.ndarray
    edges: np.ndarray
    bary: np.ndarray
    linear: np.ndarray
    fraction: np.ndarray


def bind(material, faces, intervals, weights, *, valid=True) -> Quadrature:
    """Split directed intervals on one strictly monotone cable, in node order.

    Each (link, 3) triangle pairs with a (link, 2) material interval.
    The two (link, 2, 3) barycentric endpoints follow interval direction;
    reverse both to preserve the pairing. Invalid padding and zero spans
    emit no points. Each overlap gets two Gauss points, with length weights
    expressed as fractions of the current edge, not of the whole trace.
    """
    material = np.asarray(material, dtype=np.float64)
    if material.ndim != 1 or material.size < 2 or not np.isfinite(material).all():
        raise ValueError('expected finite material coordinates for at least two nodes')
    direction = 1 if material[-1] > material[0] else -1
    axis = direction * material
    spans = np.diff(axis)
    if np.any(spans <= 0):
        raise ValueError('material coordinates must be strictly monotone')
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 3) faces')
    count = len(faces)
    intervals = np.asarray(intervals, dtype=np.float64)
    weights = np.asarray(weights)
    if intervals.shape != (count, 2) or weights.shape != (count, 2, 3):
        raise ValueError('expected two material and barycentric endpoints per link')
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean valid mask')
    links, segments, fractions, coordinates, bary = [], [], [], [], []
    gauss = np.array([-1., 1.]) / np.sqrt(3.)
    eps = np.finfo(np.float32 if weights.dtype == np.float32 else np.float64).eps
    for link in np.flatnonzero(valid):
        start, end = direction * intervals[link]
        basis = weights[link].astype(np.float64)
        if start > end:
            start, end = end, start
            basis = basis[::-1]
        if not axis[0] <= start <= end <= axis[-1]:
            raise ValueError('interval outside cable material domain')
        if np.any(faces[link] < 0) or not np.all(basis >= 0) or not np.all(abs(basis.sum(1) - 1) <= 3 * eps):
            raise ValueError('invalid face or barycentric endpoints')
        if start == end:
            continue
        for edge in range(axis.searchsorted(start, 'right') - 1, axis.searchsorted(end)):
            left, right = max(start, axis[edge]), min(end, axis[edge + 1])
            half = (right - left) / 2
            offset = half * (1 + gauss)
            local = (left - axis[edge] + offset) / spans[edge]
            trace = ((left - start + offset) / (end - start))[:, None]
            links.extend([link, link])
            segments.extend([edge, edge])
            fractions.extend([half / spans[edge]] * 2)
            coordinates.extend(local)
            bary.extend((1 - trace) * basis[0] + trace * basis[1])
    indices = np.asarray(links, dtype=np.intp)
    edge = np.asarray(segments, dtype=np.intp)
    local = np.asarray(coordinates, dtype=np.float64)
    return Quadrature(len(axis), count, indices, faces[indices], np.column_stack((edge, edge + 1)),
                      np.asarray(bary).reshape(-1, 3), np.column_stack((1 - local, local)), np.asarray(fractions))
