"""Mass and heat limited SPH surface evaporation."""

import numpy as np


def sph_surface_evaporation(vel, mass, temperature, valid, area, specific_heat, latent_heat,
                            ambient_temperature, relative_humidity, evaporation_coefficient, dt,
                            *, exposure=1, history=None):
    """Cool the initial mass once, then remove vapor at the cooled temperature.

    vel (E,N,3) sets precision. mass (kg), temperature (K), valid and area
    (m², e.g. sph_surface_exchange['area']) are (E,N). Fractional exposure,
    specific_heat (J/kg/K) and latent_heat (J/kg) are scalar or (E,N).
    Ambient K, humidity fraction, coefficient (kg/m²/s/K) and seconds are
    scalar or (E,). Drive is positive superheat times unsaturated fraction;
    no condensation or cooling below ambient. Requests are masses per step.

    Vapor takes the original velocity. Outgoing quantities are positive for
    loss, with sensible heat relative to 0 K. Inactive slots (including zero
    mass) have zero state and cleared optional history (E,N,...). Rebuild
    neighbor lists in environments flagged by neighbors_dirty.
    """
    vel = np.asarray(vel)
    dtype = vel.dtype
    if vel.ndim != 3 or vel.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 vel (env, particle, 3)')
    shape = vel.shape[:2]
    valid = np.asarray(valid, dtype=bool)
    mass, temperature, area = (np.asarray(value, dtype=dtype) for value in (mass, temperature, area))
    if any(field.shape != shape for field in (mass, temperature, area, valid)):
        raise ValueError('particle fields must match vel')
    if not np.all(np.isfinite(mass[valid]) & (mass[valid] >= 0)):
        raise ValueError('expected finite nonnegative mass')
    active = valid & (mass > 0)

    def particle(value, fill):
        value = np.asarray(value, dtype=dtype)
        if value.shape not in ((), shape):
            raise ValueError('expected scalar or (env, particle)')
        return np.where(active, value, dtype.type(fill))

    def environment(value):
        value = np.asarray(value, dtype=dtype)
        if value.shape not in ((), (len(vel),)) or not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected nonnegative finite scalar or (env,)')
        return np.broadcast_to(value, (len(vel),))[:, None]

    ambient = environment(ambient_temperature)
    humidity = environment(relative_humidity)
    coefficient = environment(evaporation_coefficient)
    step = environment(dt)
    weight = particle(exposure, 0)
    capacity = particle(specific_heat, 1)
    latent = particle(latent_heat, 1)
    old = particle(temperature, 0)
    area = particle(area, 0)
    if not np.isfinite(vel[active]).all() or not all(np.isfinite(field).all() for field in
                                                    (old, area, weight, capacity, latent)):
        raise ValueError('nonfinite active particle state')
    if np.any((old < 0) | (area < 0) | (capacity <= 0) | (latent <= 0)):
        raise ValueError('expected nonnegative temperature and area, positive specific and latent heats')
    if np.any(humidity > 1) or np.any((weight < 0) | (weight > 1)):
        raise ValueError('humidity and exposure must be fractions')

    initial = particle(mass, 0)
    velocity = np.where(active[..., None], vel, dtype.type(0))
    excess = np.maximum(old - ambient, 0)
    request = area * weight * coefficient * (1 - humidity) * excess * step
    heat_capacity = initial * capacity
    heat_limit = heat_capacity * excess / latent
    evaporated = np.minimum(np.minimum(request, initial), heat_limit)
    remaining = initial - evaporated
    live = remaining > 0
    latent_out = evaporated * latent
    drop = np.divide(latent_out, heat_capacity, out=np.zeros_like(old), where=active)
    cooled = np.where(evaporated > 0, np.maximum(old - drop, ambient), old)
    sensible_out = evaporated * capacity * cooled
    momentum_out = evaporated[..., None] * velocity
    depleted = active & ~live
    result = dict(mass=remaining, temperature=np.where(live, cooled, 0), valid=live,
                  vel=np.where(live[..., None], velocity, 0), depleted=depleted,
                  neighbors_dirty=depleted.any(axis=1), requested_mass=request,
                  evaporated_mass=evaporated, momentum_out=momentum_out,
                  latent_out=latent_out, sensible_out=sensible_out,
                  total_mass_out=evaporated.sum(axis=1), total_momentum_out=momentum_out.sum(axis=1),
                  total_latent_out=latent_out.sum(axis=1), total_sensible_out=sensible_out.sum(axis=1))
    if history is not None:
        history = np.array(history, copy=True)
        if history.shape[:2] != shape:
            raise ValueError('expected history (env, particle, ...)')
        history[~live] = 0
        result['history'] = history
    return result
