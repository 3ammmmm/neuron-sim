"""Two-sided moving SPH boundary on the current cloth mesh."""

from collections import namedtuple

import numpy as np

from neuron_sim.coupling.deformable.sph_cloth_pressure.static import BINDING
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure

Result = namedtuple('Result', BINDING.writes)


def sph_cloth_pressure(
    pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
    triangles, sample_face, barycentric, surface_density, smoothing_length,
    reference_density, pressure_coefficient, viscosity, dt,
):
    """Advance velocities only, in pos precision. Pair axes are (env, particle, sample).

    Shared triangles (F,3) and material samples (S,) with weights (S,3)
    split current face area equally per face. Winding sets the unit normal,
    not a side test: SPH boundary pressure follows the radial Poly6 gradient.
    fluid_density excludes the cloth. Fixed nodes are stationary; fixed_reaction
    is the support force on the cloth. dt is scalar or (E,).
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')

    def field(value, shape, kind=dtype):
        array = np.asarray(value, dtype=kind)
        if array.shape != shape:
            raise ValueError(f'expected {shape}, got {array.shape}')
        return array

    vel = field(vel, pos.shape)
    mass = field(mass, pos.shape[:2])
    fluid_density = field(fluid_density, mass.shape)
    valid = field(valid, mass.shape, bool)
    bad_mass = valid & (~np.isfinite(mass) | (mass <= 0))
    active = valid & ~bad_mass
    node_pos = np.asarray(node_pos, dtype=dtype)
    if node_pos.ndim != 3 or node_pos.shape[::2] != (len(pos), 3):
        raise ValueError('expected node_pos (E,V,3)')
    node_vel = field(node_vel, node_pos.shape)
    node_mass = np.broadcast_to(np.asarray(node_mass, dtype=dtype), node_pos.shape[:2])
    fixed = np.broadcast_to(np.asarray(fixed, bool), node_mass.shape)
    if np.any(~fixed & (~np.isfinite(node_mass) | (node_mass <= 0))):
        raise ValueError('free nodes require positive finite mass')
    triangles = np.asarray(triangles)
    sample_face = np.asarray(sample_face)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= node_pos.shape[1])):
        raise ValueError('invalid triangle indices')
    if (sample_face.ndim != 1 or sample_face.dtype.kind not in 'iu'
            or np.any(sample_face < 0) or np.any(sample_face >= len(triangles))):
        raise ValueError('invalid sample faces')
    weights = field(barycentric, (len(sample_face), 3))
    if not np.all(weights >= 0) or not np.all(abs(weights.sum(axis=1) - 1) <= 4 * np.finfo(dtype).eps):
        raise ValueError('expected nonnegative unit-sum barycentric weights')
    surface = field(surface_density, ())
    radius = field(smoothing_length, ())
    mu = field(viscosity, ())
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if (not np.isfinite([surface, radius, mu]).all() or radius <= 0 or surface < 0 or mu < 0
            or not np.isfinite(step).all() or np.any(step < 0)):
        raise ValueError('expected positive h and nonnegative surface density, viscosity and dt')

    corners = node_pos[:, triangles]
    edges = corners[:, :, 1:] - corners[:, :, :1]
    oriented = np.cross(edges[:, :, 0], edges[:, :, 1])
    twice_area = np.linalg.norm(oriented, axis=-1)
    normal = np.divide(oriented, twice_area[..., None], out=np.zeros_like(oriented), where=twice_area[..., None] > 0)
    area = twice_area / 2
    count = np.bincount(sample_face.astype(np.intp), minlength=len(triangles))
    sample_area = area[:, sample_face] / count[sample_face].astype(dtype)
    boundary_mass = surface * sample_area
    nodes = triangles[sample_face]
    next_node_vel = np.where(fixed[..., None], 0, node_vel)
    sample_pos = (node_pos[:, nodes] * weights[..., None]).sum(axis=2)
    sample_vel = (next_node_vel[:, nodes] * weights[..., None]).sum(axis=2)

    pair_valid = active[:, :, None] & (boundary_mass[:, None, :] > 0)
    env, particle, sample = np.nonzero(pair_valid)
    delta = pos[env, particle] - sample_pos[env, sample]
    distance2 = (delta * delta).sum(axis=-1)
    radius2 = radius * radius
    inside = distance2 < radius2
    pair_valid[env, particle, sample] = inside
    pair = np.nonzero(pair_valid)
    fluid = pair[:2]
    boundary = pair[0], pair[2]
    scale = dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    factor = 1 - distance2[inside] / radius2
    pair_density = np.zeros(pair_valid.shape, dtype)
    pair_density[pair] = boundary_mass[boundary] * (scale * (factor * factor * factor))
    increment = pair_density.sum(axis=2)
    density = np.where(active, fluid_density, 0) + increment
    pressure = sph_pressure(density, np.asarray(reference_density, dtype=dtype),
                            np.asarray(pressure_coefficient, dtype=dtype), active, eos='linear')
    rho = density[fluid]
    if np.any(~np.isfinite(rho) | (rho <= 0)):
        raise ValueError('interacting particles require positive finite density')
    gradient = (-6 * scale / radius2 * factor * factor)[:, None] * delta[inside]
    strength = -mass[fluid] * boundary_mass[boundary] * (2 * pressure[fluid] / (rho * rho))
    laplacian = dtype.type(45 / np.pi) / radius**6 * (radius - np.sqrt(distance2[inside]))
    drag = mu * (mass[fluid] / rho * (boundary_mass[boundary] / rho)) * laplacian
    pair_pressure = np.zeros((*pair_valid.shape, 3), dtype)
    pair_viscosity = np.zeros_like(pair_pressure)
    pair_pressure[pair] = strength[:, None] * gradient
    pair_viscosity[pair] = drag[:, None] * (sample_vel[boundary] - vel[fluid])
    pressure_force = pair_pressure.sum(axis=2)
    viscosity_force = pair_viscosity.sum(axis=2)
    force = pressure_force + viscosity_force
    reaction = -(pair_pressure + pair_viscosity).sum(axis=1)
    node_force = np.zeros_like(node_pos)
    np.add.at(node_force, (slice(None), nodes), reaction[:, :, None] * weights[..., None])
    support = np.where(fixed[..., None], -node_force, 0)

    def advance(velocity, load, inertia, enabled):
        index = np.nonzero(enabled & (step[:, None] != 0) & np.any(load != 0, axis=-1))
        velocity[index] += step[index[0], None] * (load[index] / inertia[index][:, None])

    next_vel = vel.copy()
    advance(next_vel, force, mass, active)
    advance(next_node_vel, node_force, node_mass, ~fixed)
    return Result(area, normal, sample_area, sample_pos, sample_vel, pair_valid, pair_density,
                  pair_pressure, pair_viscosity, increment, density, pressure, pressure_force,
                  viscosity_force, force, reaction, node_force, support, next_vel, next_node_vel, bad_mass)
