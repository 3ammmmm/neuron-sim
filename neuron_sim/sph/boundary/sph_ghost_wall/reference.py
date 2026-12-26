"""SPH wall ghosts from supplied fluid/sample neighbors in world coordinates."""

import numpy as np


def sph_ghost_wall(
    pos, vel, mass, density, pressure, valid, boundary_pos, boundary_normal,
    boundary_mass, boundary_valid, wall_id, wall_center, wall_vel, wall_omega,
    pair, pair_valid, smoothing_length, viscosity, body_acceleration, *, slip,
):
    """Return ghost density, pressure, velocity, fluid pressure and viscous forces,
    wall reaction and torque about wall_center, all in pos precision.

    Scalar fields use (E,N) for fluid, (E,B) for samples and (E,W) for walls;
    vectors append xyz. Each enabled (E,P,2) slot is a local (fluid,sample)
    pair, counting repeats. wall_id maps samples to walls. h and dynamic
    viscosity are shared scalars; acceleration is (3,) or (E,3).

    Normalize Poly6 weights per sample, averaging rho, p + rho*g·(xb-xi)
    and relative velocity. 'slip' reflects only its normal component (normals
    need not be unit); 'no_slip' reflects all components. Unsupported samples
    have zero state and no interaction. Boundary masses are effective masses.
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

    def slots(value, width, kind=dtype):
        array = np.asarray(value, dtype=kind)
        if array.ndim != 3 or len(array) != len(pos) or array.shape[-1] != width:
            raise ValueError(f'expected shape (E,count,{width})')
        return array

    vel = field(vel, pos.shape)
    mass = field(mass, pos.shape[:2])
    density = field(density, mass.shape)
    pressure = field(pressure, mass.shape)
    valid = field(valid, mass.shape, bool)
    boundary_pos = slots(boundary_pos, 3)
    boundary_normal = field(boundary_normal, boundary_pos.shape)
    boundary_mass = field(boundary_mass, boundary_pos.shape[:2])
    boundary_valid = field(boundary_valid, boundary_mass.shape, bool)
    wall_id = field(wall_id, boundary_mass.shape, None)
    wall_center = slots(wall_center, 3)
    wall_vel = field(wall_vel, wall_center.shape)
    wall_omega = field(wall_omega, wall_center.shape)
    pair = slots(pair, 2, None)
    pair_valid = field(pair_valid, pair.shape[:2], bool)
    if pair.dtype.kind not in 'iu' or wall_id.dtype.kind not in 'iu':
        raise ValueError('pair and wall_id must contain integers')
    radius = field(smoothing_length, ())
    mu = field(viscosity, ())
    gravity = np.asarray(body_acceleration, dtype=dtype)
    if gravity.shape not in ((3,), (len(pos), 3)) or not np.isfinite(gravity).all():
        raise ValueError('expected finite body_acceleration (3,) or (E,3)')
    gravity = np.broadcast_to(gravity, (len(pos), 3))
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(mu) or mu < 0:
        raise ValueError('expected positive finite smoothing length and nonnegative finite viscosity')
    if slip not in ('slip', 'no_slip'):
        raise ValueError('expected slip or no_slip')

    env, slot = np.nonzero(pair_valid)
    particle, sample = pair[env, slot].T
    if (np.any(particle < 0) or np.any(particle >= mass.shape[1])
            or np.any(sample < 0) or np.any(sample >= boundary_mass.shape[1])):
        raise ValueError('pair endpoint out of range')
    enabled = valid[env, particle] & boundary_valid[env, sample]
    env, particle, sample = env[enabled], particle[enabled], sample[enabled]
    delta = pos[env, particle] - boundary_pos[env, sample]
    squared = np.sum(delta * delta, axis=1)
    radius2 = radius * radius
    shape = np.maximum(1 - squared / radius2, 0)
    weight = shape * shape * shape
    inside = weight > 0
    env = env[inside]
    fluid = env, particle[inside]
    boundary = env, sample[inside]
    delta, shape, weight = delta[inside], shape[inside], weight[inside]
    rho = density[fluid]
    if np.any(~np.isfinite(rho) | (rho <= 0)):
        raise ValueError('interacting density must be positive and finite')

    total = np.zeros_like(boundary_mass)
    np.add.at(total, boundary, weight)
    active = np.nonzero(total > 0)
    owner = wall_id[active]
    if np.any(owner < 0) or np.any(owner >= wall_center.shape[1]):
        raise ValueError('wall_id out of range')
    wall = active[0], owner
    arm = boundary_pos[active] - wall_center[wall]
    point_vel = np.zeros_like(boundary_pos)
    point_vel[active] = wall_vel[wall] + np.cross(wall_omega[wall], arm)
    fraction = weight / total[boundary]
    ghost_density = np.zeros_like(total)
    ghost_pressure = np.zeros_like(total)
    ghost_vel = np.zeros_like(boundary_pos)
    corrected = pressure[fluid] - rho * np.sum(gravity[env] * delta, axis=1)
    np.add.at(ghost_density, boundary, fraction * rho)
    np.add.at(ghost_pressure, boundary, fraction * corrected)
    np.add.at(ghost_vel, boundary, fraction[:, None] * (vel[fluid] - point_vel[boundary]))
    relative = ghost_vel[active]
    if slip == 'slip':
        normal = boundary_normal[active]
        norm2 = np.sum(normal * normal, axis=1)
        if np.any(~np.isfinite(norm2) | (norm2 <= 0)):
            raise ValueError('slip requires nonzero finite normals')
        projection = np.sum(relative * normal, axis=1) / norm2
        relative = relative - 2 * projection[:, None] * normal
    else:
        relative = -relative
    ghost_vel[active] = point_vel[active] + relative

    scale = dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    grad = (-6 * scale / radius2 * (shape * shape))[:, None] * delta
    ghost_rho = ghost_density[boundary]
    terms = pressure[fluid] / (rho * rho) + ghost_pressure[boundary] / (ghost_rho * ghost_rho)
    push = (-mass[fluid] * boundary_mass[boundary] * terms)[:, None] * grad
    laplacian = dtype.type(45 / np.pi) / radius**6 * (radius - np.sqrt(squared[inside]))
    drag = mu * ((mass[fluid] / rho) * (boundary_mass[boundary] / ghost_rho)) * laplacian
    viscous = drag[:, None] * (ghost_vel[boundary] - vel[fluid])
    pressure_force = np.zeros_like(pos)
    viscosity_force = np.zeros_like(pos)
    sample_force = np.zeros_like(boundary_pos)
    reaction = np.zeros_like(wall_center)
    torque = np.zeros_like(wall_center)
    np.add.at(pressure_force, fluid, push)
    np.add.at(viscosity_force, fluid, viscous)
    np.add.at(sample_force, boundary, -(push + viscous))
    np.add.at(reaction, wall, sample_force[active])
    np.add.at(torque, wall, np.cross(arm, sample_force[active]))
    return ghost_density, ghost_pressure, ghost_vel, pressure_force, viscosity_force, reaction, torque
