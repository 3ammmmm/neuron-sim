"""Explicit SPH interface transport and thermal/solutal capillary forces."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.transport.sph_scalar_transport.reference import run as transport


def sph_solutal_capillary(pos, vel, mass, density, material, temperature, concentration,
                          smoothing_length, diffusivity, tension, temperature_slope,
                          concentration_slope, dt, valid, pair, pair_valid, *, gradient_threshold=0):
    """Advance velocity and a single mass fraction from the same old state.

    pos, vel: (E,N,3); particle fields: (E,N); undirected local pair IDs:
    (E,P,2), enabled by pair_valid (E,P). Each enabled slot counts once.
    Tension = tension + temperature_slope*T + concentration_slope*c, with
    scalar or (E,) coefficients and dt. T can be relative to a reference.
    Both interface endpoints are required for diffusion and curvature.
    Only unlike phases exchange force; phase 0 receives the traction.
    pair_exchange is mass received, not concentration change.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel, mass, density, temperature, concentration = (
        np.asarray(field, dtype=dtype) for field in (vel, mass, density, temperature, concentration))
    material = np.asarray(material)
    valid = np.asarray(valid, bool)
    fields = mass, density, temperature, concentration, material, valid
    if vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in fields):
        raise ValueError('particle fields must match pos')
    if material.dtype.kind not in 'biu' or np.any(valid & (material != 0) & (material != 1)):
        raise ValueError('expected binary material IDs')
    radius = np.asarray(smoothing_length, dtype=dtype)
    threshold = np.asarray(gradient_threshold, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if threshold.ndim or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('expected nonnegative finite gradient_threshold')
    base, thermal, solutal, step = (np.broadcast_to(np.asarray(value, dtype=dtype), (len(pos),))
                                    for value in (tension, temperature_slope, concentration_slope, dt))
    if not np.isfinite((base, thermal, solutal)).all():
        raise ValueError('expected finite tension coefficients')
    active = valid & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    active &= (mass > 0) & (density > 0) & np.isfinite(mass) & np.isfinite(density)
    active &= np.isfinite(temperature) & np.isfinite(concentration)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)

    pair = np.asarray(pair)
    flags = np.asarray(pair_valid, bool)
    if flags.ndim != 2 or len(flags) != len(pos) or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (E,P,2) and pair_valid (E,P)')
    env, slot = np.nonzero(flags)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    delta = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    distance2 = np.sum(delta * delta, axis=-1)
    inside = (distance2 > 0) & (distance2 < radius**2)
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    index = env[:, None], ends
    scale = dtype.type(945 / (32 * np.pi)) / radius**5
    kernel = (scale * (1 - distance2[inside] / radius**2)**2)[:, None] * delta[inside]
    weights = volume[index][:, ::-1]

    def reconstruct(jump):
        result = np.zeros_like(pos)
        np.add.at(result, index, (weights * jump[:, None])[..., None] * kernel[:, None])
        return result

    phase = material[right].astype(dtype) - material[left].astype(dtype)
    gradient = reconstruct(phase)
    length = norm(gradient)
    interface = length > threshold
    normal = np.zeros_like(pos)
    normal[interface] = gradient[interface] / length[interface, None]
    shared = interface[left] & interface[right]
    surface_slots = np.zeros_like(flags)
    surface_slots[env, slot] = shared
    ledger = transport(pos, mass, density, concentration[..., None], radius, diffusivity, step,
                       active, pair, surface_slots)

    def tangent(field):
        raw = reconstruct(field[right] - field[left])
        projected = raw - normal * np.sum(raw * normal, axis=-1, keepdims=True)
        return np.where(interface[..., None], projected, 0)

    concentration_tangent = tangent(concentration)
    temperature_tangent = tangent(temperature)
    traction = thermal[:, None, None] * temperature_tangent + solutal[:, None, None] * concentration_tangent
    sigma = np.zeros_like(mass)
    rows = np.nonzero(active)[0]
    sigma[active] = base[rows] + thermal[rows] * temperature[active] + solutal[rows] * concentration[active]
    bending = np.sum((normal[left] - normal[right]) * kernel, axis=-1)
    curvature = np.zeros_like(mass)
    np.add.at(curvature, index, weights * np.where(shared, bending, 0)[:, None])
    pressure = sigma * curvature
    mean = (normal[left] + normal[right]) * 0.5
    stress = (traction[left] + traction[right]) * 0.5
    normal_stress = (pressure[left] + pressure[right]) * 0.5
    projected = np.sum(mean * mean, axis=-1, keepdims=True) * stress
    projected -= np.sum(mean * stress, axis=-1, keepdims=True) * mean
    area = volume[left] * volume[right] * norm(kernel)
    first = np.zeros((*flags.shape, 3), dtype=dtype)
    first[env, slot] = (shared * phase * area)[:, None] * (projected + normal_stress[:, None] * mean)
    force, _ = sph_pair_force_gather(pair, first, flags, pos.shape[1])
    updated = vel.copy()
    moving = np.nonzero((step[:, None] > 0) & np.any(force != 0, axis=-1))
    updated[moving] += step[moving[0], None] * (force[moving] / mass[moving][:, None])
    return dict(gradient=gradient, normal=normal, interface=interface, curvature=curvature,
                concentration_tangent=concentration_tangent, temperature_tangent=temperature_tangent,
                tension=sigma, traction=traction, pair_force=np.stack((first, -first), axis=2), force=force,
                vel=updated, concentration=ledger['concentration'][..., 0], exchange=ledger['exchange'][..., 0],
                pair_exchange=ledger['pair_exchange'][..., 0])
