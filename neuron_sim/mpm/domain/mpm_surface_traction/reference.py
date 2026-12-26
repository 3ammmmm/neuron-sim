"""MPM surface loads on a supplied spatial stencil."""

from typing import NamedTuple

import numpy as np


class SurfaceLoad(NamedTuple):
    area_vector: np.ndarray
    pressure_force: np.ndarray
    tangent_force: np.ndarray
    particle_force: np.ndarray
    particle_torque: np.ndarray
    grid_force: np.ndarray
    grid_torque: np.ndarray
    material_load: np.ndarray
    material_deposit: np.ndarray
    total_load: np.ndarray
    total_deposit: np.ndarray


def mpm_surface_traction(position, reference_area, deformation_gradient, pressure, traction,
                         material, particle_valid, node_index, weight, neighbor_valid, nnode, nmaterial):
    """Transport oriented areas and scatter forces and their moments about the world origin.

    Particle scalars are (env, particle); append xyz for vectors, (3, 3) for F,
    or a slot axis for the stencil. All reals share float32 or float64 precision.
    Positive pressure acts inward. World traction is projected onto the current
    tangent plane; both densities are per current area. Singular F is allowed.

    Invalid or unsupported particles and zero current areas give zero outputs.
    Use only positive valid weights, without renormalization. Grid torque is the
    weighted particle moment, not a moment recomputed at the node. Load and
    deposit are (force, torque) concatenated on the last axis, before and after
    weighting, by (env, material) and by env. IDs are local and zero-based.
    """
    slots = neighbor_valid & (weight > 0) & particle_valid[..., None]
    rows, points = np.nonzero(slots.any(axis=-1))
    first, second, third = np.moveaxis(deformation_gradient[rows, points], -1, 0)
    cofactor = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=-1)
    area = np.zeros_like(position)
    area[rows, points] = np.einsum('bij,bj->bi', cofactor, reference_area[rows, points])
    size = np.hypot.reduce(area, axis=-1)
    rows, points = np.nonzero(size > 0)
    phase = material[rows, points]
    if np.any(phase < 0) or np.any(phase >= nmaterial):
        raise IndexError('active material outside material table')

    magnitude = size[rows, points, None]
    normal = area[rows, points] / magnitude
    density = traction[rows, points]
    pressure_force = np.zeros_like(position)
    tangent_force = np.zeros_like(position)
    pressure_force[rows, points] = -pressure[rows, points, None] * area[rows, points]
    tangent_force[rows, points] = magnitude * (density - normal * (density * normal).sum(axis=-1, keepdims=True))
    force = pressure_force + tangent_force
    torque = np.zeros_like(position)
    torque[rows, points] = np.cross(position[rows, points], force[rows, points])
    load = np.concatenate((force, torque), axis=-1)

    env, particle, slot = np.nonzero(slots & (size > 0)[..., None])
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    contribution = weight[env, particle, slot, None] * load[env, particle]
    grid = np.zeros((len(position), nnode, 6), dtype=position.dtype)
    by_material = np.zeros((len(position), nmaterial, 6), dtype=position.dtype)
    deposited = np.zeros_like(by_material)
    np.add.at(grid, (env, node), contribution)
    np.add.at(by_material, (rows, phase), load[rows, points])
    np.add.at(deposited, (env, material[env, particle]), contribution)
    return SurfaceLoad(area, pressure_force, tangent_force, force, torque, grid[..., :3], grid[..., 3:],
                       by_material, deposited, load.sum(axis=1), grid.sum(axis=1))
