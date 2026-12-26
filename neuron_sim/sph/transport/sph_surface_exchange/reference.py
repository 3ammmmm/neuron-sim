"""Ambient convection and radiation on a three-dimensional SPH free surface."""

import numpy as np


def sph_surface_exchange(pos, mass, density, temperature, heat_capacity, valid, boundary,
                         pair, pair_valid, smoothing_length, ambient_temperature,
                         convection_coefficient, emissivity, dt, *, gradient_threshold=0):
    """Advance fluid temperatures in kelvin, with positive heat into the fluid.

    pos (E,N,3) sets precision. Particle fields (E,N) include boundary samples
    needing only valid positions. Each enabled unordered pair (E,P,2) counts
    once per endpoint inside h. With V=m/rho, the inward Poly6 color gradient
    g=sum V_j grad_i W gives area V_i |g| above the scalar threshold. Without
    fluid neighbors use the area of an equal-volume sphere instead. A boundary
    sample in the outward half-space (any direction for an isolated particle)
    blocks the entire patch. Boundary samples do not contribute to g or heat.

    Ambient temperature, convection coefficient (W/m²/K), emissivity and dt
    are scalars or (E,). Rates are W at old temperatures; heat (J) is their
    sum times dt, external_heat (E,) its particle sum. Explicit Euler uses
    total heat_capacity (J/K). Invalid fluid states retain their temperature.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    fields = [np.asarray(value, dtype=dtype) for value in (mass, density, temperature, heat_capacity)]
    mass, density, temperature, heat_capacity = fields
    valid = np.asarray(valid, dtype=bool)
    boundary = np.asarray(boundary, dtype=bool)
    if any(field.shape != pos.shape[:2] for field in (*fields, valid, boundary)):
        raise ValueError('particle fields must match pos (env, particle)')
    radius = np.asarray(smoothing_length, dtype=dtype)
    threshold = np.asarray(gradient_threshold, dtype=dtype)
    if radius.ndim or threshold.ndim or not np.isfinite([radius, threshold]).all() or radius <= 0 or threshold < 0:
        raise ValueError('expected finite scalar smoothing_length > 0 and gradient_threshold >= 0')

    def environment(value):
        value = np.asarray(value, dtype=dtype)
        if value.shape not in ((), (len(pos),)) or not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected nonnegative finite scalar or (env,)')
        return np.broadcast_to(value, (len(pos),))[:, None]

    ambient = environment(ambient_temperature)
    coefficient = environment(convection_coefficient)
    emission = environment(emissivity)
    if np.any(emission > 1):
        raise ValueError('emissivity must not exceed one')
    step = environment(dt)
    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(enabled)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')

    present = valid & np.isfinite(pos).all(axis=-1)
    fluid = present & ~boundary & (mass > 0) & (density > 0) & (heat_capacity > 0) & (temperature >= 0)
    for field in fields:
        fluid &= np.isfinite(field)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=fluid)
    env = np.repeat(env, 2)
    center, other = ends.ravel(), ends[:, ::-1].ravel()
    keep = fluid[env, center] & (fluid | (present & boundary))[env, other]
    env, center, other = env[keep], center[keep], other[keep]
    delta = pos[env, other] - pos[env, center]
    distance2 = np.sum(delta * delta, axis=-1)
    inside = distance2 < radius * radius
    neighbor = inside & fluid[env, other]
    left = env[neighbor], center[neighbor]
    right = env[neighbor], other[neighbor]
    radial = 1 - distance2[neighbor] / (radius * radius)
    weight = volume[right] * (dtype.type(945 / (32 * np.pi)) / radius**5) * radial**2
    gradient = np.zeros_like(pos)
    np.add.at(gradient, left, weight[:, None] * delta[neighbor])
    isolated = fluid.copy()
    isolated[left] = False
    length = np.linalg.norm(gradient, axis=-1)
    surface = isolated | (length > threshold)
    wall = inside & boundary[env, other]
    patch = env[wall], center[wall]
    outward = np.sum(gradient[patch] * delta[wall], axis=-1) < 0
    covered = np.zeros_like(fluid)
    np.logical_or.at(covered, patch, surface[patch] & (isolated[patch] | outward))
    exposed = surface & ~covered
    area = volume * length
    area[isolated] = np.cbrt(dtype.type(36 * np.pi) * volume[isolated]**2)
    area[~exposed] = 0

    old = np.where(exposed, temperature, ambient)
    difference = ambient - old
    convection_rate = area * coefficient * difference
    radiation_rate = area * emission * dtype.type(5.670374419e-8) * difference * (ambient + old) * (ambient**2 + old**2)
    heat_rate = convection_rate + radiation_rate
    heat = step * heat_rate
    updated = temperature.copy()
    moving = heat != 0
    updated[moving] += heat[moving] / heat_capacity[moving]
    return dict(gradient=gradient, isolated=isolated, surface=surface, covered=covered, exposed=exposed,
                area=area, convection_rate=convection_rate, radiation_rate=radiation_rate, heat_rate=heat_rate,
                heat=heat, external_heat=heat.sum(axis=1), temperature=updated)
