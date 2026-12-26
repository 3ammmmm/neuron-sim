"""Boussinesq thermal buoyancy relative to each SPH material's hydrostatic state."""

import numpy as np

from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_thermal_buoyancy(pos, vel, mass, valid, temperature, reference_temperature,
                         reference_density, thermal_expansion, gravity, acceleration, dt):
    """Advance (E,N,3) particles in pos precision with semi-implicit Euler.

    mass, valid and temperature are (E,N). Material fields broadcast to (E,N);
    gravity is (3,) or (E,3), acceleration matches pos and dt is scalar or (E,).
    For small thermal shifts, delta_rho/rho0 = -beta*(T-T0). Subtracting the
    reference pressure gradient rho0*g leaves delta_rho*g per unit volume,
    with reference volume mass/rho0. No full gravity is added to acceleration.

    Disabled, nonfinite or nonpositive-mass/reference-density particles freeze
    with zero contributions. Zero expansion suppresses only the thermal term.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    shape = pos.shape[:2]
    vel = np.asarray(vel, dtype=dtype)
    acceleration = np.asarray(acceleration, dtype=dtype)
    mass = np.asarray(mass, dtype=dtype)
    temperature = np.asarray(temperature, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or acceleration.shape != pos.shape:
        raise ValueError('vel and acceleration must match pos')
    if mass.shape != shape or valid.shape != shape or temperature.shape != shape:
        raise ValueError('expected mass, valid and temperature (env, particle)')
    temp0, rho0, beta = (np.broadcast_to(np.asarray(field, dtype=dtype), shape)
                         for field in (reference_temperature, reference_density, thermal_expansion))
    gravity = np.asarray(gravity, dtype=dtype)
    if gravity.shape not in ((3,), (len(pos), 3)):
        raise ValueError('expected gravity (3,) or (env, 3)')
    gravity = np.broadcast_to(gravity, (len(pos), 3))
    dt = np.asarray(dt, dtype=dtype)
    if dt.shape not in ((), (len(pos),)) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite nonnegative dt scalar or (env,)')

    bad_mass = valid & (~np.isfinite(mass) | (mass <= 0))
    active = valid & ~bad_mass & (rho0 > 0) & np.isfinite(gravity).all(axis=1)[:, None]
    for field in (temperature, temp0, rho0, beta):
        active &= np.isfinite(field)
    for vector in (pos, vel, acceleration):
        active &= np.isfinite(vector).all(axis=2)

    env, particle = np.nonzero(active)
    index = env, particle
    fraction = -beta[index] * (temperature[index] - temp0[index])
    density_delta = np.zeros(shape, dtype=dtype)
    density_delta[index] = rho0[index] * fraction
    buoyancy_acc = np.zeros_like(pos)
    buoyancy_acc[index] = fraction[:, None] * gravity[env]
    force = np.zeros_like(pos)
    force[index] = mass[index][:, None] * buoyancy_acc[index]
    total = np.zeros_like(pos)
    total[index] = acceleration[index] + buoyancy_acc[index]
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, np.zeros_like(pos), total, dt, active)
    return dict(density_delta=density_delta, buoyancy_acc=buoyancy_acc, buoyancy_force=force,
                acceleration=total, pos=new_pos, vel=new_vel, active=active, bad_mass=bad_mass)
