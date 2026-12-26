"""Conservative heat exchange between SPH particles and sampled cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


class CableHeat(NamedTuple):
    temperature: np.ndarray
    node_temperature: np.ndarray
    particle_heat: np.ndarray
    node_heat: np.ndarray
    sample_heat: np.ndarray
    sample_valid: np.ndarray


def sph_cable_heat(pos, temperature, heat_capacity, position, node_temperature, node_heat_capacity,
                   edges, smoothing_length, conductance, dt, *, fraction=0.5, arc_weight=1,
                   mass=1, density=1, valid=True, node_valid=True, edge_valid=True) -> CableHeat:
    """Advance both temperatures once, using pos (E,N,3) precision and old states.

    position is (E,M,3). Each static edges (S,2) row samples a segment at
    fraction, representing arc_weight times its current length. For multiple
    samples repeat the row and partition the weight. Conductance is W/(m K).
    Fields broadcast over particles, nodes or samples; h is scalar, dt scalar
    or (E,). Capacities are J/K. All heat outputs are step totals in J, positive
    inward (sample_heat positive into cable). sample_valid means a nondegenerate
    enabled sample with positive arc weight and at least one supported particle.

    Each particle/sample link requests g = dt times its share of conductance.
    Sum g at particles and distribute g to nodes with interpolation weights b.
    Divide each link by max(1, particle_sum/Cp + sum(b * node_sum/Cn)).
    For one link this caps transfer at equilibrium of the particle and sample;
    shared degrees of freedom budget capacity across all incident links.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    position = np.asarray(position, dtype=dtype)
    if position.ndim != 3 or position.shape[::2] != (len(pos), 3):
        raise ValueError('expected position (E,M,3)')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (S,2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    def mask(value, shape):
        result = np.broadcast_to(value, shape)
        if result.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return result

    def state(points, temp, capacity, enabled):
        shape = points.shape[:2]
        temp, capacity = field(temp, shape), field(capacity, shape)
        active = mask(enabled, shape) & np.isfinite(points).all(-1) & np.isfinite(temp)
        active &= np.isfinite(capacity) & (capacity > 0)
        return temp, np.where(active, capacity, 1), active

    temperature, capacity, particles = state(pos, temperature, heat_capacity, valid)
    node_temperature, node_capacity, nodes = state(position, node_temperature, node_heat_capacity, node_valid)
    mass, density = field(mass, particles.shape), field(density, particles.shape)
    particles &= np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=particles)
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite scalar smoothing_length')
    shape = (len(pos), len(edges))
    fraction, arc_weight, conductance = (field(value, shape) for value in (fraction, arc_weight, conductance))
    step = field(dt, (len(pos),))[:, None]
    for value in (fraction, arc_weight, conductance, step):
        if np.any(~np.isfinite(value) | (value < 0)):
            raise ValueError('expected finite nonnegative sampling parameters and dt')
    if np.any(fraction > 1):
        raise ValueError('fraction must not exceed one')

    left, right = edges.T
    enabled = mask(edge_valid, shape) & nodes[:, left] & nodes[:, right] & (arc_weight > 0)
    origin = np.where(enabled[..., None], position[:, left], 0)
    delta = np.where(enabled[..., None], position[:, right], 0) - origin
    length = norm(delta)
    sample_pos = origin + fraction[..., None] * delta
    basis = np.stack((1 - fraction, fraction), axis=-1)
    sample_temp = np.sum(basis * np.where(enabled[..., None], node_temperature[:, edges], 0), axis=-1)
    arc = length * arc_weight
    sample_valid = enabled & (length > 0)

    def weights(index):
        usable = particles & sample_valid[:, index, None]
        offset = np.subtract(pos, sample_pos[:, index, None], out=np.zeros_like(pos), where=usable[..., None])
        kernel = np.maximum(1 - np.sum((offset / radius)**2, axis=-1), 0)**3
        return np.where(usable, volume * kernel, 0)

    def distribute(amount):
        result = np.zeros_like(node_temperature)
        np.add.at(result, (np.arange(len(pos))[:, None, None], edges), basis * amount[..., None])
        return result

    demand = step * conductance * arc
    totals = np.ones_like(arc)
    particle_load = np.zeros_like(temperature)
    for index in range(len(edges)):
        weight = weights(index)
        total = weight.sum(axis=1)
        sample_valid[:, index] &= total > 0
        totals[:, index] = np.where(total > 0, total, 1)
        particle_load += weight / totals[:, index, None] * demand[:, index, None]
    particle_load /= capacity
    node_load = distribute(np.where(sample_valid, demand, 0)) / node_capacity
    sample_load = np.sum(basis * node_load[:, edges], axis=-1)

    particle_heat = np.zeros_like(temperature)
    sample_heat = np.zeros_like(arc)
    for index in range(len(edges)):
        weight = weights(index)
        difference = np.subtract(temperature, sample_temp[:, index, None],
                                 out=np.zeros_like(temperature), where=weight > 0)
        limit = np.maximum(1, particle_load + sample_load[:, index, None])
        heat = weight / totals[:, index, None] * demand[:, index, None] / limit * difference
        particle_heat -= heat
        sample_heat[:, index] = heat.sum(axis=1)
    node_heat = distribute(sample_heat)

    def advance(temp, heat, capacity):
        return np.add(temp, heat / capacity, out=temp.copy(), where=heat != 0)

    return CableHeat(advance(temperature, particle_heat, capacity), advance(node_temperature, node_heat, node_capacity),
                     particle_heat, node_heat, sample_heat, sample_valid)
