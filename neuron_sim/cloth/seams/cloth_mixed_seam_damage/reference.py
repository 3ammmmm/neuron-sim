"""Rate-independent cohesive damage between sampled cloth edge frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.seams.cloth_mixed_seam_damage.static import BINDING as BINDING
from neuron_sim.cloth.core.cloth_hinge_bending.reference import _principal
from neuron_sim.cloth.seams.cloth_seam_rotation.reference import _dot, _frames


class MixedSeamDamage(NamedTuple):
    opening: np.ndarray
    slip: np.ndarray
    angle: np.ndarray
    equivalent: np.ndarray
    damage: np.ndarray
    failed: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def advance(position, edges, coordinate, stiffness, onset, failure, damage=0.0,
            target_angle=0.0, active=True, reset=False) -> MixedSeamDamage:
    """Evaluate one displacement step, carrying only damage to the next call.

    Positions (env,node,3) and cloth_seam_rotation edges (seam,side,start/end/tip,endpoint)
    define two edge midpoints. Positive separation along side 0's normal is
    opening; slip is the full in-plane gap in world coordinates. Angle is the
    signed fold; bending uses its principal difference from target_angle.

    Stiffness and positive onset scales broadcast to (env,seam,3), ordered
    opening, slip, bend. Other fields broadcast to (env,seam). The norm of
    normalized modes drives a linear damage envelope from 1 to failure (>1).
    Reset precedes loading. Inactive/degenerate seams freeze history. Valid
    geometry remains observable after failure. Dissipation is energy lost at
    fixed current geometry, not power. Moments are about each side's midpoint.
    """
    position = np.asarray(position)
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env,node,3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    edges = np.asarray(edges)
    if edges.shape[1:] != (2, 3, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (seam,2,3,2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise IndexError('cloth node index out of bounds')
    shape = (len(position), len(edges))

    def field(value, dimensions=shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), dimensions)
        if not np.isfinite(array).all():
            raise ValueError('expected finite seam parameters')
        return array

    coordinate = field(coordinate, edges.shape[:-1])
    stiffness = field(stiffness, shape + (3,))
    onset = field(onset, shape + (3,))
    failure, damage = field(failure), field(damage)
    if np.any((coordinate < 0) | (coordinate > 1)) or np.any((damage < 0) | (damage > 1)):
        raise ValueError('coordinate and damage must lie in [0,1]')
    if np.any(stiffness < 0) or np.any(onset <= 0) or np.any(failure <= 1):
        raise ValueError('expected stiffness >= 0, onset > 0 and failure > 1')
    active, reset = np.broadcast_to(active, shape), np.broadcast_to(reset, shape)
    if active.dtype != np.bool_ or reset.dtype != np.bool_:
        raise TypeError('expected boolean masks')

    weights = np.stack((1 - coordinate, coordinate), axis=-1)[..., None]
    samples = np.where(active[..., None, None, None, None], position[:, edges], 0)
    points = (weights * samples).sum(axis=-2)
    _, normals, angle, couple, gradient, valid = _frames(points, active)
    normal = normals[:, :, 0]
    centers = points[..., :2, :].mean(axis=-2)
    gap = np.where(valid[..., None], centers[:, :, 1] - centers[:, :, 0], 0)
    height = _dot(gap, normal)
    opening = np.maximum(height, 0)
    slip = gap - height[..., None] * normal
    bend = np.where(valid, _principal(angle - field(target_angle)), 0)
    modes = np.stack((opening, np.linalg.norm(slip, axis=-1), bend), axis=-1)
    equivalent = np.linalg.norm(modes / onset, axis=-1)
    old = np.where(reset, 0, damage)
    updated = np.maximum(old, np.clip((equivalent - 1) / (failure - 1), 0, 1))
    potential = 0.5 * _dot(stiffness, modes**2)
    energy = (1 - updated) * potential
    dissipation = (updated - old) * potential

    tensile, shear, bending = np.moveaxis(stiffness * (1 - updated)[..., None], -1, 0)
    traction = (tensile * opening)[..., None] * normal + shear[..., None] * slip
    force = np.stack((traction, -traction), axis=2)
    torque = -bending * bend
    moment = torque[..., None, None] * couple
    moment[:, :, 0] += np.cross(gap, traction)
    point_force = torque[..., None, None, None] * gradient
    point_force[..., :2, :] += 0.5 * force[..., None, :]

    start, end, tip = np.moveaxis(points[:, :, 0], 2, 0)
    edge, arm = end - start, tip - start
    area = np.where(valid, _dot(normal, np.cross(edge, arm)), 1)
    tilt = (tensile * opening - shear * height) / area
    end_load = (tilt * _dot(normal, np.cross(slip, arm)))[..., None] * normal
    tip_load = (tilt * _dot(normal, np.cross(edge, slip)))[..., None] * normal
    point_force[:, :, 0] += np.stack((-end_load - tip_load, end_load, tip_load), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), edges), weights * point_force[..., None, :])
    return MixedSeamDamage(opening, slip, angle, equivalent, updated, updated == 1, energy,
                           dissipation, force, moment, point_force, node_force, valid)
