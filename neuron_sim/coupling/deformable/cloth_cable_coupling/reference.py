"""Compliant links between cloth triangles and cable segments."""

from typing import NamedTuple

import numpy as np


class CoupledSide(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


class ClothCableCoupling(NamedTuple):
    cloth: CoupledSide
    cable: CoupledSide


def cloth_cable_coupling(
    cloth_position, cloth_velocity, cable_position, cable_velocity, bindings, weights, coordinate,
    stiffness, damping, cloth_mass, cable_mass, dt, *, cloth_fixed=False, cable_fixed=False, active=True,
) -> ClothCableCoupling:
    """Apply zero-rest vector springs and dashpots, then advance both meshes once.

    States are (env, node, 3). Shared binding rows list three cloth indices
    then two cable indices. Barycentric weights broadcast to (env, link, 3);
    segment coordinate (0 at first end), stiffness, damping and active to
    (env, link). Disabled links may contain padding and have zero point fields.
    Mass and fixed broadcast to (env, node); dt is scalar or (env, 1).
    Point fields and loads are pre-step. Fixed nodes retain both input vectors.
    """
    dtype = cloth_position.dtype
    for position, velocity in ((cloth_position, cloth_velocity), (cable_position, cable_velocity)):
        if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
                or len(position) != len(cloth_position)):
            raise ValueError('expected matching (env, node, 3) states')
        if dtype not in (np.float32, np.float64) or position.dtype != dtype or velocity.dtype != dtype:
            raise TypeError('states must share a float32 or float64 dtype')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 5) bindings')
    shape = (len(cloth_position), len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected a boolean active mask')
    env, link = np.nonzero(active)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (shape[0], 1))

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)[active, None]

    bary = np.broadcast_to(np.asarray(weights, dtype=dtype), (*shape, 3))[active]
    fraction = field(coordinate)
    if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(axis=1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('expected barycentric weights in [0, 1] summing to one')
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected segment coordinate in [0, 1]')
    segment = np.concatenate((1 - fraction, fraction), axis=1)
    spring, drag = field(stiffness), field(damping)
    for coefficient in (spring, drag):
        if not np.all(np.isfinite(coefficient) & (coefficient >= 0)):
            raise ValueError('expected finite nonnegative coefficients')

    def interpolate(position, velocity, nodes, basis):
        if np.any(nodes < 0) or np.any(nodes >= position.shape[1]):
            raise IndexError('active binding index out of range')
        if np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0):
            raise ValueError('expected distinct indices within each element')
        indices = (env[:, None], nodes)
        point = np.zeros((*shape, 3), dtype=dtype)
        speed = np.zeros_like(point)
        point[active] = (basis[..., None] * position[indices]).sum(axis=1)
        speed[active] = (basis[..., None] * velocity[indices]).sum(axis=1)
        return point, speed

    faces, edges = bindings[link, :3], bindings[link, 3:]
    cloth_point = interpolate(cloth_position, cloth_velocity, faces, bary)
    cable_point = interpolate(cable_position, cable_velocity, edges, segment)
    gap = cable_point[0][active] - cloth_point[0][active]
    relative = cable_point[1][active] - cloth_point[1][active]
    force = spring * gap + drag * relative

    def advance(position, velocity, mass, fixed, nodes, basis, point, speed, load):
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed masks')
        mass = np.broadcast_to(np.asarray(mass, dtype=dtype), fixed.shape)
        if not np.all(mass[~fixed] > 0):
            raise ValueError('free nodes require positive mass')
        point_force = np.zeros_like(point)
        point_force[active] = load
        total = np.zeros_like(position)
        np.add.at(total, (env[:, None], nodes), basis[..., None] * load[:, None, :])
        reaction = np.where(fixed[..., None], -total, 0)
        moving = ~fixed & (step != 0)
        interval = np.broadcast_to(step, fixed.shape)[moving, None]
        next_velocity, next_position = velocity.copy(), position.copy()
        next_velocity[moving] += interval * (total[moving] / mass[moving, None])
        next_position[moving] += interval * next_velocity[moving]
        return CoupledSide(point, speed, point_force, total, reaction, next_position, next_velocity)

    return ClothCableCoupling(
        advance(cloth_position, cloth_velocity, cloth_mass, cloth_fixed, faces, bary, *cloth_point, force),
        advance(cable_position, cable_velocity, cable_mass, cable_fixed, edges, segment, *cable_point, -force),
    )
