"""Two-way compliant ties between FEM and cloth material points."""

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


class FemClothCoupling(NamedTuple):
    fem: CoupledSide
    cloth: CoupledSide
    gap: np.ndarray
    relative_velocity: np.ndarray
    normal_gap: np.ndarray
    tangent_gap: np.ndarray
    normal_velocity: np.ndarray
    tangent_velocity: np.ndarray
    normal_force: np.ndarray
    tangent_force: np.ndarray


def fem_cloth_coupling(
    fem_position, fem_velocity, fem_nodes, fem_weights,
    cloth_position, cloth_velocity, cloth_nodes, cloth_weights,
    normal, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping,
    fem_inv_mass, cloth_inv_mass, dt, *, fem_fixed=False, cloth_fixed=False, active=True,
) -> FemClothCoupling:
    """Apply zero-length spring-dampers and advance both meshes semi-implicitly.

    States are (env, node, 3). Global index rows are FEM faces or embedded
    tets (tie, 3 or 4) and cloth triangles (tie, 3). Weights broadcast to
    (env, tie, corner). Supply current world normals (env, tie, 3), not
    necessarily unit. Coefficients and active broadcast to (env, tie).
    Disabled ties may be padded and have zero point fields.

    Gap and relative velocity are cloth minus FEM before the step. Normal
    and tangent fields are world vectors; force components act on FEM.
    Inverse masses and fixed masks broadcast to each (env, node), dt to
    (env, 1). Fixed nodes keep both states and report balancing reactions.
    """
    dtype = fem_position.dtype
    nenv = len(fem_position)
    fem_nodes, cloth_nodes = np.asarray(fem_nodes), np.asarray(cloth_nodes)
    if fem_nodes.ndim != 2 or fem_nodes.shape[1] not in (3, 4) or cloth_nodes.shape != (len(fem_nodes), 3):
        raise ValueError('expected paired FEM face/tet and cloth triangle rows')
    shape = (nenv, len(fem_nodes))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected a boolean active mask')
    env, row = np.nonzero(active)

    def points(values):
        result = np.zeros((*shape, 3), dtype=dtype)
        result[active] = values
        return result

    def sample(position, velocity, nodes, weights):
        if position.ndim != 3 or position.shape[::2] != (nenv, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching (env, node, 3) states')
        if dtype not in (np.float32, np.float64) or position.dtype != dtype or velocity.dtype != dtype:
            raise TypeError('expected matching float32 or float64 states')
        if nodes.dtype.kind not in 'iu':
            raise TypeError('expected integer node indices')
        indices = nodes[row]
        if np.any(indices < 0) or np.any(indices >= position.shape[1]):
            raise IndexError('active node index out of range')
        width = nodes.shape[1]
        bary = np.broadcast_to(np.asarray(weights, dtype=dtype), (*shape, width))[active]
        if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(axis=1) - 1) > width * np.finfo(dtype).eps):
            raise ValueError('expected barycentric weights summing to one')
        vertices = (env[:, None], indices)
        weight = bary[..., None]
        return (weight * position[vertices]).sum(1), (weight * velocity[vertices]).sum(1), vertices, weight

    fem = sample(fem_position, fem_velocity, fem_nodes, fem_weights)
    cloth = sample(cloth_position, cloth_velocity, cloth_nodes, cloth_weights)
    gap = cloth[0] - fem[0]
    relative = cloth[1] - fem[1]
    axis = np.broadcast_to(np.asarray(normal, dtype=dtype), (*shape, 3))[active]
    scale = np.max(abs(axis), axis=1, keepdims=True)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('expected finite nonzero active normals')
    axis /= scale
    norm_squared = (axis * axis).sum(axis=1, keepdims=True)

    def project(vector):
        return axis * ((axis * vector).sum(axis=1, keepdims=True) / norm_squared)

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)[active]
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative coefficients')
        return field[:, None]

    normal_gap, normal_velocity = project(gap), project(relative)
    tangent_gap, tangent_velocity = gap - normal_gap, relative - normal_velocity
    normal_force = coefficient(normal_stiffness) * normal_gap + coefficient(normal_damping) * normal_velocity
    tangent_force = coefficient(tangent_stiffness) * tangent_gap + coefficient(tangent_damping) * tangent_velocity
    force = normal_force + tangent_force
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv, 1))

    def advance(sampled, load, position, velocity, inv_mass, fixed):
        point_position, point_velocity, vertices, weight = sampled
        node_force = np.zeros_like(position)
        np.add.at(node_force, vertices, weight * load[:, None, :])
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed masks')
        inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), fixed.shape)
        free = ~fixed & (step != 0)
        delta = np.broadcast_to(step, fixed.shape)[free, None]
        next_position, next_velocity = position.copy(), velocity.copy()
        next_velocity[free] += delta * inv_mass[free, None] * node_force[free]
        next_position[free] += delta * next_velocity[free]
        reaction = np.where(fixed[..., None], -node_force, 0)
        return CoupledSide(points(point_position), points(point_velocity), points(load), node_force,
                           reaction, next_position, next_velocity)

    return FemClothCoupling(
        advance(fem, force, fem_position, fem_velocity, fem_inv_mass, fem_fixed),
        advance(cloth, -force, cloth_position, cloth_velocity, cloth_inv_mass, cloth_fixed),
        points(gap), points(relative), points(normal_gap), points(tangent_gap),
        points(normal_velocity), points(tangent_velocity), points(normal_force), points(tangent_force),
    )
