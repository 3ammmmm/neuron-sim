"""Conservative SPH mass-fraction diffusion followed by solutal buoyancy."""

import numpy as np

from neuron_sim.sph.transport.sph_scalar_transport.reference import run as transport
from neuron_sim.sph.transport.sph_thermal_buoyancy.reference import sph_thermal_buoyancy


def sph_solutal_buoyancy(pos, vel, mass, valid, density, concentration, smoothing_length,
                         diffusivity, pair, pair_valid, reference_concentration, reference_density,
                         solutal_coefficient, gravity, acceleration, dt):
    """Advance one closed (E,N) concentration field and (E,N,3) particle state.

    Input density weights diffusion, not the Boussinesq feedback. Each enabled
    (E,P,2) slot, including repeats, shares both endpoints' old mass budgets.
    pair_exchange is mass received per endpoint; exchange is its particle sum.
    Material fields broadcast to (E,N). After diffusion, delta_rho/rho0 =
    beta*(c_new-c_ref): for positive beta, enrichment accelerates along gravity
    (3,) or (E,3). Background acceleration excludes hydrostatically balanced
    gravity. dt is scalar or (E,); all arithmetic follows pos precision.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    shape = pos.shape[:2]
    vel, acceleration, density, concentration, gravity = (
        np.asarray(value, dtype=pos.dtype) for value in (vel, acceleration, density, concentration, gravity))
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or acceleration.shape != pos.shape:
        raise ValueError('vel and acceleration must match pos')
    if not valid.shape == density.shape == concentration.shape == shape:
        raise ValueError('expected valid, density and concentration (env, particle)')
    if gravity.shape not in ((3,), (len(pos), 3)):
        raise ValueError('expected gravity (3,) or (env, 3)')
    gravity = np.broadcast_to(gravity, (len(pos), 3))
    reference, rho0, beta = (np.broadcast_to(np.asarray(value, dtype=pos.dtype), shape)
                             for value in (reference_concentration, reference_density, solutal_coefficient))

    rho0 = np.where(np.isfinite(density) & (density > 0), rho0, 0)
    exchanging = valid & np.isfinite(gravity).all(axis=-1)[:, None] & (rho0 > 0)
    for field in (reference, rho0, beta):
        exchanging &= np.isfinite(field)
    for vector in (vel, acceleration):
        exchanging &= np.isfinite(vector).all(axis=-1)
    flux = transport(pos, mass, density, concentration[..., None], smoothing_length, diffusivity,
                     dt, exchanging, pair, pair_valid)
    updated = flux['concentration'][..., 0]
    result = sph_thermal_buoyancy(pos, vel, mass, valid, updated, reference, rho0, -beta,
                                  gravity, acceleration, dt)
    result.update(concentration=updated, pair_exchange=flux['pair_exchange'][..., 0],
                  exchange=flux['exchange'][..., 0])
    return result
