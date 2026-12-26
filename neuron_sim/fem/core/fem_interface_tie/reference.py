"""Area-integrated compliant ties between paired FEM boundary points."""

from typing import NamedTuple

import numpy as np


class InterfaceSide(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray


class FemInterfaceTie(NamedTuple):
    side_a: InterfaceSide
    side_b: InterfaceSide
    normal_traction: np.ndarray
    tangent_traction: np.ndarray


def fem_interface_tie(
    position_a, velocity_a, nodes_a, weights_a,
    position_b, velocity_b, nodes_b, weights_b,
    normal, area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, *, active=True,
) -> FemInterfaceTie:
    """Evaluate zero-rest-gap ties without advancing either volume mesh.

    Each side has states (env, node, 3), triangle node IDs (point, 3) in
    its own volume numbering, and barycentric weights (point, 3). Faces may
    repeat. Supply current world normals (env, point, 3), not necessarily
    unit, and quadrature areas, coefficients and active mask (env, point).
    These fields and the weights broadcast. Inactive or zero-area rows
    may contain padding and return zero point fields.

    Both traction vectors act on A, using B minus A displacement and
    velocity. Point forces include area once; node forces include all
    incident points, even on fixed nodes.
    """
    dtype = position_a.dtype
    nenv = len(position_a)
    nodes_a, nodes_b = np.asarray(nodes_a), np.asarray(nodes_b)
    if nodes_a.ndim != 2 or nodes_a.shape[1] != 3 or nodes_b.shape != nodes_a.shape:
        raise ValueError('expected paired triangle indices (point, 3)')
    shape = (nenv, len(nodes_a))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    area = np.broadcast_to(np.asarray(area, dtype=dtype), shape)
    if not np.all(np.isfinite(area[active]) & (area[active] >= 0)):
        raise ValueError('expected finite nonnegative areas')
    env, point = np.nonzero(active & (area != 0))

    def sample(position, velocity, nodes, weights):
        if position.ndim != 3 or position.shape[::2] != (nenv, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching states (env, node, 3)')
        if dtype not in (np.float32, np.float64) or position.dtype != dtype or velocity.dtype != dtype:
            raise TypeError('expected matching float32 or float64 states')
        if nodes.dtype.kind not in 'iu':
            raise TypeError('expected integer triangle indices')
        indices = nodes[point]
        if np.any(indices < 0) or np.any(indices >= position.shape[1]):
            raise IndexError('interface node out of range')
        bary = np.broadcast_to(np.asarray(weights, dtype=dtype), (*shape, 3))[env, point]
        if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(1) - 1) > 3 * np.finfo(dtype).eps):
            raise ValueError('expected barycentric weights summing to one')
        vertices = (env[:, None], indices)
        factors = bary[..., None]
        return (position[vertices] * factors).sum(1), (velocity[vertices] * factors).sum(1), vertices, factors

    side_a = sample(position_a, velocity_a, nodes_a, weights_a)
    side_b = sample(position_b, velocity_b, nodes_b, weights_b)
    gap = side_b[0] - side_a[0]
    relative = side_b[1] - side_a[1]
    axis = np.broadcast_to(np.asarray(normal, dtype=dtype), (*shape, 3))[env, point]
    scale = np.max(abs(axis), axis=1, keepdims=True)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('expected finite nonzero interface normals')
    axis /= scale
    squared = (axis * axis).sum(1, keepdims=True)

    def project(vector):
        return axis * ((axis * vector).sum(1, keepdims=True) / squared)

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)[env, point]
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative interface coefficients')
        return field[:, None]

    normal_gap, normal_speed = project(gap), project(relative)
    normal_load = coefficient(normal_stiffness) * normal_gap + coefficient(normal_damping) * normal_speed
    tangent_load = (coefficient(tangent_stiffness) * (gap - normal_gap)
                    + coefficient(tangent_damping) * (relative - normal_speed))
    force = area[env, point, None] * (normal_load + tangent_load)

    def points(values):
        result = np.zeros((*shape, 3), dtype=dtype)
        result[env, point] = values
        return result

    def assemble(position, side, load):
        location, speed, vertices, factors = side
        node_force = np.zeros_like(position)
        np.add.at(node_force, vertices, factors * load[:, None])
        return InterfaceSide(points(location), points(speed), points(load), node_force)

    return FemInterfaceTie(assemble(position_a, side_a, force), assemble(position_b, side_b, -force),
                           points(normal_load), points(tangent_load))
