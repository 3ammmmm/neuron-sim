"""Conservative SPH heat and solute transport with joint Boussinesq feedback."""

import numpy as np

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_heat_transport.reference import sph_heat_transport
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.transport.sph_scalar_transport.reference import run as scalar_transport


def sph_double_diffusion(pos, vel, mass, valid, temperature, concentration, heat_capacity,
                         conductivity, diffusivity, reference_density, reference_temperature,
                         reference_concentration, thermal_expansion, solutal_contraction,
                         gravity, acceleration, smoothing_length, capacity, dt, *, fixed=False,
                         cumulative_heat=0, cumulative_exchange=0, reset=False):
    """Advance one frame in pos precision, rebuilding one shared pair list.

    pos, vel and background acceleration are (E,N,3); mass, valid, temperature
    and concentration are (E,N). Material fields, fixed and ledgers broadcast
    to (E,N); diffusivity is scalar, gravity (3,) or (E,3), dt scalar or (E,).
    Use reference density for both transport weights. Heat capacity is total
    J/K; solute capacity is mass. Zero transport does not disable feedback.

    Both exchanges are positive inward, including fixed reservoirs, which
    retain all four states and exert no mutual flux. Inactive particles freeze
    without occupying slots. For a local restart supply fresh state rows and
    set reset (E,) to clear those ledgers before adding this step's transfers.
    Pass back pos, vel, temperature, concentration and both cumulative fields.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    shape = pos.shape[:2]
    vel = np.asarray(vel, dtype=dtype)
    acceleration = np.asarray(acceleration, dtype=dtype)
    mass, temperature, concentration = (np.asarray(value, dtype=dtype)
                                        for value in (mass, temperature, concentration))
    valid = np.asarray(valid, bool)
    if vel.shape != pos.shape or acceleration.shape != pos.shape:
        raise ValueError('vel and acceleration must match pos')
    if not mass.shape == valid.shape == temperature.shape == concentration.shape == shape:
        raise ValueError('expected particle fields (env, particle)')
    fixed = np.broadcast_to(np.asarray(fixed, bool), shape)
    reset = np.broadcast_to(np.asarray(reset, bool), (len(pos),))
    gravity = np.asarray(gravity, dtype=dtype)
    if gravity.shape not in ((3,), (len(pos), 3)) or np.ndim(diffusivity):
        raise ValueError('expected gravity (3,) or (env,3) and scalar diffusivity')
    gravity = np.broadcast_to(gravity, (len(pos), 3))

    def particle_field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    materials = tuple(map(particle_field, (heat_capacity, conductivity, reference_density,
                                           reference_temperature, reference_concentration,
                                           thermal_expansion, solutal_contraction)))
    heat_capacity, conductivity, rho0, temp0, conc0, beta, gamma = materials
    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(gravity).all(axis=1)[:, None]
    for vector in (pos, vel, acceleration):
        active &= np.isfinite(vector).all(axis=2)
    for field in (*materials, temperature, concentration):
        active &= np.isfinite(field)
    active &= (rho0 > 0) & (heat_capacity > 0) & (conductivity >= 0)

    neighbors = sph_cell_neighbors(pos, active, (0, 0, 0), smoothing_length, smoothing_length, capacity)
    enabled = neighbors.pair_valid.copy()
    env, slot = np.nonzero(enabled)
    enabled[env, slot] &= ~fixed[env[:, None], neighbors.pair[env, slot]].all(axis=1)
    slots = active, neighbors.pair, enabled, fixed
    heat = sph_heat_transport(pos, mass, rho0, temperature, conductivity, heat_capacity,
                              smoothing_length, dt, *slots, np.zeros_like(mass))
    solute = scalar_transport(pos, mass, rho0, concentration[..., None], smoothing_length,
                              diffusivity, dt, *slots)
    heat_exchange = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))[:, None] * heat['heat_rate']
    exchange = solute['exchange'][..., 0]

    def accumulate(previous, amount):
        history = particle_field(previous).copy()
        history[reset] = 0
        np.add(history, amount, out=history, where=amount != 0)
        return history

    temperature = heat['temperature']
    concentration = solute['concentration'][..., 0]
    fraction = np.zeros_like(mass)
    fraction[active] = (gamma[active] * (concentration[active] - conc0[active])
                        - beta[active] * (temperature[active] - temp0[active]))
    density_delta = np.zeros_like(mass)
    density_delta[active] = rho0[active] * fraction[active]
    moving = active & ~fixed
    index = np.nonzero(moving)
    buoyancy = np.zeros_like(pos)
    buoyancy[index] = fraction[index][:, None] * gravity[index[0]]
    force = np.zeros_like(pos)
    force[index] = mass[index][:, None] * buoyancy[index]
    total = np.zeros_like(pos)
    total[index] = acceleration[index] + buoyancy[index]
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, np.zeros_like(pos), total, dt, moving)
    return dict(**neighbors._asdict(), active=active, temperature=temperature, concentration=concentration,
                pair_heat_rate=heat['pair_heat_rate'], pair_exchange=solute['pair_exchange'][..., 0],
                heat_exchange=heat_exchange, exchange=exchange,
                cumulative_heat=accumulate(cumulative_heat, heat_exchange),
                cumulative_exchange=accumulate(cumulative_exchange, exchange), density_delta=density_delta,
                buoyancy_acc=buoyancy, buoyancy_force=force, acceleration=total, pos=new_pos, vel=new_vel)
