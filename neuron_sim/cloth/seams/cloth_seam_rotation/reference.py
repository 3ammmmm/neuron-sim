"""Rotational springs between independently sampled cloth edge frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_hinge_bending.reference import _principal


class ClothSeamRotation(NamedTuple):
    tangent: np.ndarray
    normal: np.ndarray
    angle: np.ndarray
    angular_velocity: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    moment: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def _dot(left, right):
    return (left * right).sum(axis=-1)


def _frames(points, active):
    """Resolve dθ = axis · (dω₁ − dω₀) as a unit couple on each triangle."""
    start, end, tip = np.moveaxis(points, -2, 0)
    edge, arm = end - start, tip - start
    area = np.cross(edge, arm)
    length = np.linalg.norm(edge, axis=-1)
    size = np.linalg.norm(area, axis=-1)
    threshold = np.finfo(points.dtype).eps * length * np.linalg.norm(arm, axis=-1)
    valid = active & (size > threshold).all(axis=-1)
    length = np.where(valid[..., None], length, 1)
    size = np.where(valid[..., None], size, 1)
    mask = valid[..., None, None]
    along = np.where(mask, edge / length[..., None], 0)
    up = np.where(mask, area / size[..., None], 0)
    first, second = np.moveaxis(along, 2, 0)
    reverse = _dot(first, second) < 0
    second = np.where(reverse[..., None], -second, second)
    tangent = np.stack((first, second), axis=2)
    left, right = np.moveaxis(up, 2, 0)
    right = np.where(reverse[..., None], right, -right)
    normal = np.stack((left, right), axis=2)

    axis = (first + second) / (1 + _dot(first, second))[..., None]
    transported = left - _dot(left, second)[..., None] * axis
    sine = _dot(second, np.cross(transported, right))
    angle = _principal(np.arctan2(sine, np.where(valid, _dot(transported, right), 1)))

    couple = np.stack((-axis, axis), axis=2)
    across = np.cross(up, along)
    tip_load = _dot(couple, along) * length / size
    tip_grad = tip_load[..., None] * up
    tilt = _dot(couple, across) + _dot(arm, along) * tip_load
    end_grad = (_dot(couple, up)[..., None] * across - tilt[..., None] * up) / length[..., None]
    gradient = np.stack((-end_grad - tip_grad, end_grad, tip_grad), axis=3)
    return tangent, normal, angle, couple, gradient, valid


def cloth_seam_rotation(position, velocity, edges, coordinate, target_angle=0.0, stiffness=1.0,
                        damping=0.0, fixed=False, active=True, previous_angle=None) -> ClothSeamRotation:
    """Evaluate seam twist on matching (env, node, 3) float32/64 states.

    Each (seam, 2 sides, 3 samples, 2 endpoints) index row samples start,
    end and an interior tip per panel. Coordinates broadcast to (seam,2,3),
    from 0 at the first endpoint to 1 at the second. Order the first side
    along the seam; flip the second tangent if opposed. Opposite interior
    rays give zero fold. Twist is right-handed from side 0 to 1 after the
    shortest rotation aligning tangents. At perpendicularity use input order.

    Scalars broadcast to (env,seam), fixed to (env,node). Angles and target
    errors use (-pi,pi]; previous_angle optionally lifts the measured angle
    to the nearest turn. Rate comes from node velocities, not frame differences.
    Moment is the world couple per side; dissipation is positive loss power.
    Released or degenerate pairs contribute zero, including frame outputs.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 4 or edges.shape[1:] != (2, 3, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer sample edges (seam, 2, 3, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise IndexError('cloth node index out of bounds')
    coordinate = np.broadcast_to(np.asarray(coordinate, dtype=dtype), edges.shape[:-1])
    if not np.all((coordinate >= 0) & (coordinate <= 1)):
        raise ValueError('material coordinates must lie in [0, 1]')
    shape = (len(position), len(edges))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    weights = np.stack((1 - coordinate, coordinate), axis=-1)[..., None]

    def sample(state):
        values = np.where(active[..., None, None, None, None], state[:, edges], 0)
        return (values * weights).sum(axis=-2)

    tangent, normal, angle, couple, gradient, valid = _frames(sample(position), active)

    def field(value):
        result = np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), shape), 0)
        if not np.isfinite(result).all():
            raise ValueError('expected finite parameters on valid seams')
        return result

    spring, viscosity = field(stiffness), field(damping)
    if np.any(spring < 0) or np.any(viscosity < 0):
        raise ValueError('expected nonnegative stiffness and damping')
    error = _principal(angle - field(target_angle))
    if previous_angle is not None:
        previous = field(previous_angle)
        angle = previous + _principal(angle - previous)
    speed = np.where(valid[..., None, None, None], sample(velocity), 0)
    rate = (gradient * speed).sum(axis=(-3, -2, -1))
    torque = -(spring * error + viscosity * rate)
    moment = torque[..., None, None] * couple
    force = torque[..., None, None, None] * gradient
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), edges), weights * force[..., None, :])
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothSeamRotation(tangent, normal, angle, rate, 0.5 * spring * error**2, viscosity * rate**2,
                             moment, force, node_force, reaction, valid)
