"""Pressure loads on closed, oriented cloth chambers."""

from typing import NamedTuple

import numpy as np


class ClothPressure(NamedTuple):
    chamber: np.ndarray
    face_valid: np.ndarray
    closed: np.ndarray
    volume: np.ndarray
    inverted: np.ndarray
    valid: np.ndarray
    pressure_diff: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray


def _chambers(faces):
    owners = {}
    triangles = set()
    for index, vertices in enumerate(faces.tolist()):
        key = tuple(sorted(vertices))
        if len(set(key)) != 3 or key in triangles:
            raise ValueError('expected distinct triangles with three different vertices')
        triangles.add(key)
        for edge in zip(vertices, vertices[1:] + vertices[:1], strict=True):
            if edge in owners:
                raise ValueError('non-manifold edge or inconsistent winding')
            owners[edge] = index

    neighbors = [[] for _ in faces]
    for (start, end), index in owners.items():
        if (end, start) not in owners:
            raise ValueError('open cloth topology is unsupported')
        neighbors[index].append(owners[end, start])

    chamber = np.full(len(faces), -1, dtype=np.intp)
    anchors = []
    for index, vertices in enumerate(faces):
        if chamber[index] != -1:
            continue
        label = len(anchors)
        anchors.append(vertices[0])
        chamber[index] = label
        stack = [index]
        while stack:
            for other in neighbors[stack.pop()]:
                if chamber[other] == -1:
                    chamber[other] = label
                    stack.append(other)
    return chamber, np.asarray(anchors, dtype=np.intp)


def cloth_pressure(position: np.ndarray, faces: np.ndarray, reference_volume, coefficient,
                   external_pressure, active=True) -> ClothPressure:
    """Apply outward pressure to float32/64 positions (E, V, 3).

    Integer faces (F, 3) must form closed shells with opposite directed
    edge pairs. Open, duplicate or inconsistently wound input raises ValueError
    even for inactive faces. Edge-connected chambers are numbered by first
    face; chamber (F,) maps faces to columns. Vertex-only contact is allowed.

    Boolean active broadcasts to (E, F). An inactive, nonfinite or collapsed face clears
    face_valid and disables its whole chamber (closed=False, volume=0).
    Otherwise volume is signed: outward winding is positive. Zero volume and
    inversion (volume < 0) retain the diagnostic volume but give no loads.

    Positive reference_volume, coefficient (internal pressure at reference
    volume) and external_pressure broadcast to (E, C). For valid chambers
    pressure_diff = coefficient * reference_volume / volume - external_pressure;
    otherwise it is zero. Each corner receives one third of the current face
    load. Forces have shapes (E, F, 3) and (E, V, 3); chamber states are (E, C).
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    chamber, anchors = _chambers(faces)
    active = np.broadcast_to(active, (len(position), len(faces)))
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    shape = (len(position), len(anchors))

    def parameter(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    reference = parameter(reference_volume)
    if not np.all(reference > 0):
        raise ValueError('expected positive reference volume')

    finite = np.isfinite(position).all(axis=-1)
    points = np.where(finite[..., None], position, 0)
    start, first, second = np.moveaxis(points[:, faces], 2, 0)
    twice_area = np.cross(first - start, second - start)
    face_valid = active & finite[:, faces].all(axis=-1) & np.any(twice_area != 0, axis=-1)
    closed = np.ones(shape, dtype=bool)
    groups = (slice(None), chamber)
    np.logical_and.at(closed, groups, face_valid)
    offset = start - points[:, anchors[chamber]]
    volume = np.zeros(shape, dtype=dtype)
    np.add.at(volume, groups, np.sum(offset * twice_area, axis=-1))
    volume = np.where(closed, volume / 6, 0)
    valid = volume > 0
    pressure = np.zeros_like(volume)
    np.divide(parameter(coefficient) * reference, volume, out=pressure, where=valid)
    np.subtract(pressure, parameter(external_pressure), out=pressure, where=valid)
    force = pressure[:, chamber, None] * (twice_area / 2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), force[:, :, None, :] / 3)
    return ClothPressure(chamber, face_valid, closed, volume, volume < 0, valid, pressure, force, node_force)
