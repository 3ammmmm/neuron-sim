"""Signed dihedral springs on ordered triangle pairs."""

from typing import NamedTuple

import numpy as np


class HingeBending(NamedTuple):
    angle: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _principal(angle):
    half = angle.dtype.type(np.pi)
    period = half + half
    reduced = np.fmod(angle, period)
    return np.where(reduced <= -half, reduced + period, np.where(reduced > half, reduced - period, reduced))


def cloth_hinge_bending(
    position: np.ndarray, hinges: np.ndarray, rest_angle=0.0, stiffness=1.0, active=True
) -> HingeBending:
    """Evaluate hinges (H, 4) on float32/64 positions (E, V, 3).

    Row (a,b,c,d) joins faces (a,b,c) and (b,a,d). Angle is the
    right-handed rotation from the first normal to the second about a->b.
    Angle and angle minus rest are wrapped to (-pi, pi]; at the energy
    cusp use the +pi side. Energy is stiffness * wrapped_error**2 / 2.

    Parameters broadcast to (E, H), as do angle, energy and valid outputs.
    Force is the negative energy gradient in row order (E, H, 4, 3);
    node_force sums it into position order. Inactive rows, zero edges or
    either face's origin angle sine <= dtype epsilon give false and zeros.
    All indices must be in range, including inactive rows.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if position.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if np.any(hinges < 0) or np.any(hinges >= position.shape[1]):
        raise IndexError('hinge vertex out of bounds')
    shape = (len(position), len(hinges))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')

    points = np.where(active[..., None, None], position[:, hinges], 0)
    start, end, left, right = np.moveaxis(points, 2, 0)
    edge = end - start
    length = np.hypot.reduce(edge, axis=-1)
    sides = np.stack((left - start, right - end), axis=2)
    normals = np.cross(np.stack((edge, -edge), axis=2), sides)
    area2 = np.hypot.reduce(normals, axis=-1)
    threshold = np.finfo(position.dtype).eps * length[..., None] * np.hypot.reduce(sides, axis=-1)
    valid = active & np.all(area2 > threshold, axis=-1)
    length = np.where(valid, length, 1)
    axis = np.where(valid[..., None], edge, 0) / length[..., None]
    area2 = np.where(valid[..., None], area2, 1)
    unit = np.where(valid[..., None, None], normals, 0) / area2[..., None]
    first, second = np.moveaxis(unit, 2, 0)
    cosine = np.where(valid, _dot(first, second), 1)
    angle = _principal(np.arctan2(_dot(axis, np.cross(first, second)), cosine))
    rest = np.where(valid, np.asarray(rest_angle, dtype=position.dtype), 0)
    error = _principal(angle - rest)
    moment = np.where(valid, np.asarray(stiffness, dtype=position.dtype), 0) * error

    opposite = unit * ((moment * length)[..., None] / area2)[..., None]
    fraction = _dot(np.stack((left - start, right - start), axis=2), axis[..., None, :]) / length[..., None]
    at_end = -np.sum(fraction[..., None] * opposite, axis=2)
    at_start = -opposite.sum(axis=2) - at_end
    force = np.concatenate((at_start[:, :, None], at_end[:, :, None], opposite), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), hinges), force)
    return HingeBending(angle, 0.5 * moment * error, force, node_force, valid)
