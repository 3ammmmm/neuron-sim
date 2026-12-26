"""Synchronous mass diffusion followed by a diffuse-interface capillary kick."""

import numpy as np

from neuron_sim.sph.boundary.sph_diffusive_interface.static import BINDING as BINDING
from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.transport.sph_scalar_transport.reference import run as transport


def sph_diffusive_interface(pos, vel, mass, density, material, temperature, concentration,
                            smoothing_length, diffusivity, tension, temperature_slope,
                            concentration_slope, dt, valid, pair, pair_valid, *, gradient_threshold=0):
    """Return a new concentration and velocity; hold geometry and temperature fixed.

    Vectors (E,N,3), scalar fields (E,N), unique undirected pairs (E,P,2).
    Both stages use active pairs at 0 < r < h. Positive exchange is received
    mass; inventory is active mass times the committed fraction. The normal
    points up the new fraction gradient. Binary material IDs only orient the
    force (0 receives positive traction, 1 its opposite), not diffusion.
    dt and tension coefficients may vary by environment. D=0 freezes the
    fraction; zeroing all tension coefficients disables only capillarity.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    vel, mass, density, temperature, concentration = (
        np.asarray(field, dtype=dtype) for field in (vel, mass, density, temperature, concentration))
    material, valid = np.asarray(material), np.asarray(valid, bool)
    fields = mass, density, temperature, concentration, material, valid
    if vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in fields):
        raise ValueError('particle fields must match pos')
    if material.dtype.kind not in 'biu' or np.any(valid & (material != 0) & (material != 1)):
        raise ValueError('expected binary material IDs')
    radius = np.asarray(smoothing_length, dtype=dtype)
    threshold = np.asarray(gradient_threshold, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0 or np.ndim(diffusivity):
        raise ValueError('expected positive finite smoothing_length and scalar diffusivity')
    if threshold.ndim or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('expected nonnegative finite gradient_threshold')
    base, thermal, solutal, step = (np.broadcast_to(np.asarray(value, dtype=dtype), (len(pos),))
                                    for value in (tension, temperature_slope, concentration_slope, dt))
    if not np.isfinite((base, thermal, solutal)).all():
        raise ValueError('expected finite tension coefficients')
    active = valid & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    active &= np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    active &= np.isfinite(temperature) & np.isfinite(concentration)
    pair, flags = np.asarray(pair), np.asarray(pair_valid, bool)
    if flags.ndim != 2 or len(flags) != len(pos) or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (E,P,2) and pair_valid (E,P)')
    env, slot = np.nonzero(flags)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')
    keys = np.column_stack((env, np.sort(ends.astype(np.intp), axis=1)))
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError('duplicate undirected pair')
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    delta = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    dist2 = np.sum(delta * delta, axis=-1)
    inside = (dist2 > 0) & (dist2 < radius**2)
    env, slot, ends = env[inside], slot[inside], ends[inside]
    enabled = np.zeros_like(flags)
    enabled[env, slot] = True
    ledger = transport(pos, mass, density, concentration[..., None], radius, diffusivity, step,
                       active, pair, enabled)
    updated = ledger['concentration'][..., 0]
    inventory = np.multiply(mass, updated, out=np.zeros_like(mass), where=active)

    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    index = env[:, None], ends
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    weights = volume[index][:, ::-1]
    scale = dtype.type(945 / (32 * np.pi)) / radius**5
    kernel = (scale * (1 - dist2[inside] / radius**2)**2)[:, None] * delta[inside]

    def gradient_of(field):
        result = np.zeros_like(pos)
        jump = field[right] - field[left]
        np.add.at(result, index, (weights * jump[:, None])[..., None] * kernel[:, None])
        return result

    gradient = gradient_of(updated)
    length = norm(gradient)
    interface = length > threshold
    normal = np.zeros_like(pos)
    normal[interface] = gradient[interface] / length[interface, None]
    shared = interface[left] & interface[right]
    bending = np.sum((normal[left] - normal[right]) * kernel, axis=-1)
    curvature = np.zeros_like(mass)
    np.add.at(curvature, index, weights * np.where(shared, bending, 0)[:, None])
    sigma = np.zeros_like(mass)
    rows = np.nonzero(active)[0]
    sigma[active] = base[rows] + thermal[rows] * temperature[active] + solutal[rows] * updated[active]
    pressure = sigma * curvature
    heat = gradient_of(temperature)
    tangent = heat - normal * np.sum(heat * normal, axis=-1, keepdims=True)
    traction = np.where(interface[..., None], thermal[:, None, None] * tangent, 0)
    mean = (normal[left] + normal[right]) * 0.5
    stress = (traction[left] + traction[right]) * 0.5
    projected = np.sum(mean * mean, axis=-1, keepdims=True) * stress
    projected -= np.sum(mean * stress, axis=-1, keepdims=True) * mean
    normal_stress = (pressure[left] + pressure[right]) * 0.5
    phase = material[right].astype(dtype) - material[left].astype(dtype)
    area = volume[left] * volume[right] * norm(kernel)
    first = np.zeros((*flags.shape, 3), dtype=dtype)
    first[env, slot] = (shared * phase * area)[:, None] * (projected + normal_stress[:, None] * mean)
    force, _ = sph_pair_force_gather(pair, first, enabled, pos.shape[1])
    impulse = step[:, None, None] * force
    velocity = vel.copy()
    moving = np.any(impulse != 0, axis=-1)
    velocity[moving] += impulse[moving] / mass[moving, None]
    return dict(concentration=updated, inventory=inventory, pair_exchange=ledger['pair_exchange'][..., 0],
                exchange=ledger['exchange'][..., 0], gradient=gradient, interface=interface, normal=normal,
                curvature=curvature, surface_tension=sigma, traction=traction,
                pair_force=np.stack((first, -first), axis=2), force=force, impulse=impulse, vel=velocity)
