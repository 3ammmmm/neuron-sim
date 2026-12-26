"""Well-balanced SPH in a uniformly rotating frame."""

import numpy as np

from neuron_sim.sph.boundary.sph_rotating_equilibrium.static import BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.sph.core.sph_hydrostatic_balance.reference import sph_hydrostatic_balance
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_rotating_equilibrium(pos, vel, mass, valid, density, pressure, reference_density, gravity,
                             free_surface, smoothing_length, dt, omega, frame_pos, frame_quat, frame_vel):
    """Advance local (E,N,3) offsets and relative velocities, using sph_hydrostatic_balance particle fields.

    omega, instantaneous gravity and free_surface are local. The axis passes
    through the frame origin, not the zero-gauge point free_surface. Potential
    is measured from that point, with effective_gravity = -grad(potential).
    At zero spin the local step reduces to sph_hydrostatic_balance. For fixed world gravity,
    express it in the current basis at each call. Frame vectors are shared
    or per environment; frame_pos and constant frame_vel are world quantities,
    and wxyz frame_quat maps local to world. State and world outputs are at
    step end; forces, potentials and accelerations are at step start.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    nenv = len(pos)

    def frame(value, width=3):
        vector = np.asarray(value, dtype=dtype)
        if vector.shape not in ((width,), (nenv, width)) or not np.isfinite(vector).all():
            raise ValueError('expected finite shared or per-environment frame vectors')
        return np.broadcast_to(vector, (nenv, width))

    spin, origin, speed, gravity, surface = map(frame, (omega, frame_pos, frame_vel, gravity, free_surface))
    quat = frame(frame_quat, 4)
    if np.any(np.linalg.norm(quat, axis=-1) == 0):
        raise ValueError('expected nonzero frame_quat')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite nonnegative dt')
    rho0 = np.broadcast_to(np.asarray(reference_density, dtype=dtype), (nenv,))
    vel, mass, density, pressure = (np.asarray(value, dtype=dtype) for value in (vel, mass, density, pressure))
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or not valid.shape == pressure.shape == mass.shape == density.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')

    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    active &= np.isfinite(pressure) & np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    rows = np.nonzero(active)
    env = rows[0]
    rotation = np.cross(spin[env], pos[rows])
    reference = np.cross(spin, surface)
    potential = np.zeros_like(pressure)
    potential[rows] = (np.sum((surface[env] - pos[rows]) * gravity[env], axis=-1)
                       + 0.5 * (np.sum(reference**2, axis=-1)[env] - np.sum(rotation**2, axis=-1)))
    background = -rho0[:, None] * potential
    residual = np.subtract(pressure, background, where=active, out=np.zeros_like(pressure))
    zero = np.zeros(3, dtype=dtype)
    result = sph_hydrostatic_balance(pos, vel, mass, active, density, residual, rho0, zero, zero, smoothing_length, 0)

    centrifugal = np.zeros_like(pos)
    centrifugal[rows] = -np.cross(spin[env], rotation)
    effective = centrifugal.copy()
    effective[rows] += gravity[env]
    buoyancy = np.zeros_like(pos)
    buoyancy[rows] = ((density[rows] - rho0[env]) / density[rows])[:, None] * effective[rows]
    coriolis = np.zeros_like(pos)
    coriolis[rows] = -2 * np.cross(spin[env], vel[rows])
    acceleration = buoyancy + result['acceleration'] + coriolis
    next_pos, next_vel, _ = sph_particle_step(pos, vel, mass, np.zeros_like(pos), acceleration, dt, active)

    next_origin = origin + dt[:, None] * speed
    next_quat = _math.normalize(_math.quat_integrate(quat, spin, dt))
    world_pos = np.zeros_like(pos)
    world_vel = np.zeros_like(pos)
    world_pos[rows] = next_origin[env] + _math.rotate(next_pos[rows], next_quat[env])
    transport = next_vel[rows] + np.cross(spin[env], next_pos[rows])
    world_vel[rows] = speed[env] + _math.rotate(transport, next_quat[env])
    result.update(effective_potential=potential, background_pressure=background, centrifugal=centrifugal,
                  effective_gravity=effective, buoyancy_acc=buoyancy, coriolis=coriolis, acceleration=acceleration,
                  bad_mass=valid & (~np.isfinite(mass) | (mass <= 0)), pos=next_pos, vel=next_vel,
                  frame_pos=next_origin, frame_quat=next_quat, world_pos=world_pos, world_vel=world_vel)
    return {name: result[name] for name in BINDING.writes}
