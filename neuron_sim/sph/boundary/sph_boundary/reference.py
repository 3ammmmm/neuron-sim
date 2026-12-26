"""Moving SPH boundary samples and per-wall reactions in world coordinates."""

import numpy as np

from neuron_sim.sph.core.sph_pressure.reference import sph_pressure


def sph_boundary(
    pos, vel, mass, fluid_density, valid, boundary_pos, boundary_mass, boundary_valid,
    wall_id, wall_center, wall_vel, wall_omega, pair, pair_valid, smoothing_length,
    reference_density, pressure_coefficient, viscosity,
):
    """Return boundary density increment, total density, pressure, pressure force,
    viscous force, wall force and torque about wall_center, in pos precision.

    Fluid fields are (E,N), boundary fields (E,B), wall fields (E,W), with a
    trailing 3 for vectors. fluid_density excludes walls. Each enabled (E,P,2)
    entry indexes a fluid particle and boundary sample locally; repeats count.
    wall_id maps samples to local walls. Disabled slots may contain padding.

    Use Poly6 for density and its analytic gradient for pressure. Each sample
    mirrors its fluid partner's completed density and linear EOS pressure, so
    the symmetric pressure term is 2p/rho² and both viscous volumes use rho.
    Boundary masses are effective sample masses; h and viscosity are scalars.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    dtype = pos.dtype

    def field(value, shape, kind=dtype):
        array = np.asarray(value, dtype=kind)
        if array.shape != shape:
            raise ValueError(f'expected shape {shape}, got {array.shape}')
        return array

    def vectors(value):
        array = np.asarray(value, dtype=dtype)
        if array.ndim != 3 or len(array) != len(pos) or array.shape[-1] != 3:
            raise ValueError('expected vectors (E,count,3)')
        return array

    vel = field(vel, pos.shape)
    mass = field(mass, pos.shape[:2])
    fluid_density = field(fluid_density, mass.shape)
    valid = field(valid, mass.shape, bool)
    boundary_pos = vectors(boundary_pos)
    boundary_mass = field(boundary_mass, boundary_pos.shape[:2])
    boundary_valid = field(boundary_valid, boundary_mass.shape, bool)
    wall_id = field(wall_id, boundary_mass.shape, None)
    wall_center = vectors(wall_center)
    wall_vel = field(wall_vel, wall_center.shape)
    wall_omega = field(wall_omega, wall_center.shape)
    pair = np.asarray(pair)
    if pair.ndim != 3 or len(pair) != len(pos) or pair.shape[-1] != 2:
        raise ValueError('expected pair (E,P,2)')
    if pair.dtype.kind not in 'iu' or wall_id.dtype.kind not in 'iu':
        raise ValueError('pair and wall_id must contain integers')
    pair_valid = field(pair_valid, pair.shape[:2], bool)
    radius = field(smoothing_length, ())
    mu = field(viscosity, ())
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(mu) or mu < 0:
        raise ValueError('expected finite positive smoothing length and nonnegative viscosity')

    env, slot = np.nonzero(pair_valid)
    particle, sample = pair[env, slot].T
    if (np.any(particle < 0) or np.any(particle >= mass.shape[1])
            or np.any(sample < 0) or np.any(sample >= boundary_mass.shape[1])):
        raise ValueError('pair endpoint out of range')
    enabled = valid[env, particle] & boundary_valid[env, sample]
    env, particle, sample = env[enabled], particle[enabled], sample[enabled]
    owner = wall_id[env, sample]
    if np.any(owner < 0) or np.any(owner >= wall_center.shape[1]):
        raise ValueError('wall_id out of range')

    delta = pos[env, particle] - boundary_pos[env, sample]
    distance2 = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    inside = distance2 < radius2
    env = env[inside]
    fluid = env, particle[inside]
    boundary = env, sample[inside]
    wall = env, owner[inside]
    scale = dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    factor = 1 - distance2[inside] / radius2
    weight = scale * (factor * factor * factor)
    increment = np.zeros_like(mass)
    np.add.at(increment, fluid, boundary_mass[boundary] * weight)
    density = np.where(valid, fluid_density, 0) + increment
    pressure = sph_pressure(
        density, np.asarray(reference_density, dtype=dtype), np.asarray(pressure_coefficient, dtype=dtype),
        valid, eos='linear',
    )

    rho = density[fluid]
    if np.any(~np.isfinite(rho) | (rho <= 0)):
        raise ValueError('interacting particles require positive finite total density')
    grad = (-6 * scale / radius2 * factor * factor)[:, None] * delta[inside]
    strength = -mass[fluid] * boundary_mass[boundary] * (2 * pressure[fluid] / (rho * rho))
    normal = strength[:, None] * grad
    arm = boundary_pos[boundary] - wall_center[wall]
    point_vel = wall_vel[wall] + np.cross(wall_omega[wall], arm)
    laplacian = dtype.type(45 / np.pi) / radius**6 * (radius - np.sqrt(distance2[inside]))
    drag = mu * ((mass[fluid] / rho) * (boundary_mass[boundary] / rho)) * laplacian
    viscous = drag[:, None] * (point_vel - vel[fluid])

    pressure_force = np.zeros_like(pos)
    viscosity_force = np.zeros_like(pos)
    reaction = np.zeros_like(wall_center)
    torque = np.zeros_like(wall_center)
    opposite = -(normal + viscous)
    np.add.at(pressure_force, fluid, normal)
    np.add.at(viscosity_force, fluid, viscous)
    np.add.at(reaction, wall, opposite)
    np.add.at(torque, wall, np.cross(arm, opposite))
    return increment, density, pressure, pressure_force, viscosity_force, reaction, torque
