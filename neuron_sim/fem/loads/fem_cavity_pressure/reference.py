"""Polytropic gas loads on oriented FEM cavity boundaries."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_pressure.reference import _chambers


class FemCavityPressure(NamedTuple):
    volume: np.ndarray
    valid: np.ndarray
    pressure: np.ndarray
    pressure_diff: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    support_load: np.ndarray


def _anchors(faces, cavity):
    labels, counts = np.unique(cavity, return_counts=True)
    if not np.array_equal(labels, np.arange(len(labels))):
        raise ValueError('expected contiguous cavity IDs starting at zero')
    ordered = faces[np.argsort(cavity, kind='stable')]
    anchors = np.empty(len(labels), dtype=np.intp)
    start = 0
    for label, count in enumerate(counts):
        _, roots = _chambers(ordered[start:start + count])
        if len(roots) != 1:
            raise ValueError('expected one connected shell per cavity')
        anchors[label] = roots[0]
        start += count
    return anchors


def fem_cavity_pressure(position, faces, cavity, reference_volume, reference_pressure,
                        external_pressure, gamma, fixed=False, active=True) -> FemCavityPressure:
    """Apply outward gas pressure to positions (env, node, 3).

    Each face (face, 3) has a zero-based cavity ID (face,). Each cavity
    must be closed and consistently wound, including when disabled. Gas
    parameters and boolean active broadcast to (env, cavity); boolean fixed
    broadcasts to (env, node). Signed volume is retained when inactive or
    inverted, and zeroed for nonfinite geometry or collapsed triangles.
    Only active, positive volumes give pressure = p0 * (V0 / V)**gamma
    and pressure_diff = pressure - external_pressure; both vanish otherwise.
    face_force (env, face, 3) is shared equally by its three nodes. node_force
    includes fixed nodes; support_load is its fixed subset, not the reaction.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face node out of bounds')
    if cavity.shape != (len(faces),) or cavity.dtype.kind not in 'iu':
        raise ValueError('expected one integer cavity ID per face')
    anchors = _anchors(faces, cavity)
    shape = (len(position), len(anchors))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')

    def parameter(value):
        values = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(values).all():
            raise ValueError('expected finite gas parameters')
        return values

    reference = parameter(reference_volume)
    if np.any(reference <= 0):
        raise ValueError('expected positive reference volume')
    initial, outside, exponent = map(parameter, (reference_pressure, external_pressure, gamma))

    finite = np.isfinite(position).all(axis=-1)
    points = np.where(finite[..., None], position, 0)
    start, middle, end = points[:, faces].transpose(2, 0, 1, 3)
    groups = (slice(None), cavity)
    with np.errstate(over='ignore', invalid='ignore'):
        normal = np.cross(middle - start, end - start)
        complete = np.ones(shape, dtype=bool)
        face_valid = finite[:, faces].all(axis=-1) & np.any(normal != 0, axis=-1)
        np.logical_and.at(complete, groups, face_valid)
        volume = np.zeros(shape, dtype=dtype)
        offset = start - points[:, anchors[cavity]]
        np.add.at(volume, groups, np.sum(offset * normal, axis=-1))
        volume = np.where(complete & np.isfinite(volume), volume / 6, 0)
        valid = active & (volume > 0)
        ratio = np.divide(reference, volume, out=np.ones_like(volume), where=valid)
        pressure = initial * np.power(ratio, exponent)
        difference = pressure - outside
        valid &= np.isfinite(pressure) & np.isfinite(difference)
    pressure = np.where(valid, pressure, 0)
    difference = np.where(valid, difference, 0)
    area = np.where(valid[:, cavity, None], normal / 2, 0)
    face_force = difference[:, cavity, None] * area
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force[:, :, None, :] / 3)
    support_load = np.where(fixed[..., None], node_force, 0)
    return FemCavityPressure(volume, valid, pressure, difference, face_force, node_force, support_load)
