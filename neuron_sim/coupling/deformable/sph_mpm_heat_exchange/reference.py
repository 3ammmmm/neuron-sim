"""Conservative interface exchange on a fixed SPH-to-MPM neighbor table."""

from typing import NamedTuple

import numpy as np


class HeatExchange(NamedTuple):
    heat_flow: np.ndarray
    heat: np.ndarray
    particle_heat: np.ndarray
    grid_heat: np.ndarray
    particle_temperature: np.ndarray
    grid_temperature: np.ndarray


def _active(temperature, capacity, valid):
    if capacity.shape != temperature.shape or valid.shape != temperature.shape:
        raise ValueError('capacity and validity must match temperature')
    return valid & np.isfinite(temperature) & np.isfinite(capacity) & (capacity > 0)


def _advance(temperature, capacity, heat):
    result = temperature.copy()
    moving = heat != 0
    result[moving] += heat[moving] / capacity[moving]
    return result


def sph_mpm_heat_exchange(particle_temperature, grid_temperature, particle_capacity, grid_capacity,
                          node_index, conductance, dt, particle_valid, grid_valid, neighbor_valid):
    """Return old-frame power (W), limited energy (J), net gains (J) and new temperatures.

    Temperatures, heat capacities (J/K) and masks are (env, particle) or
    (env, node). Integer flat node IDs and neighbor_valid add a slot axis
    to particles. Conductance (W/K) broadcasts to these slots; dt (s) is
    scalar or (env,). Real arrays use the particle temperature precision.
    Nonfinite states, nonpositive capacities and nonpositive or nonfinite
    conductances disable their links. Repeated slots are parallel links.

    Positive edge quantities point into the particle. Limit each exposure
    to 1/(sum_p(G)/Cp + sum_g(G)/Cg). An isolated pair stops at its common
    temperature; at a shared endpoint the sum of neighbor interpolation
    weights cannot exceed one. Neither input temperature is updated in place.
    """
    particle_temperature = np.asarray(particle_temperature)
    dtype = particle_temperature.dtype
    grid_temperature = np.asarray(grid_temperature, dtype=dtype)
    if particle_temperature.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 particle temperatures (env, particle)')
    nenv = len(particle_temperature)
    if grid_temperature.ndim != 2 or len(grid_temperature) != nenv:
        raise ValueError('expected grid temperatures (env, node)')
    particle_capacity = np.asarray(particle_capacity, dtype=dtype)
    grid_capacity = np.asarray(grid_capacity, dtype=dtype)
    particles = _active(particle_temperature, particle_capacity, np.asarray(particle_valid, dtype=bool))
    nodes = _active(grid_temperature, grid_capacity, np.asarray(grid_valid, dtype=bool))
    node_index = np.asarray(node_index)
    neighbor_valid = np.asarray(neighbor_valid, dtype=bool)
    if node_index.ndim != 3 or node_index.shape[:2] != particles.shape or node_index.dtype.kind not in 'iu':
        raise ValueError('expected integer node_index (env, particle, slot)')
    if neighbor_valid.shape != node_index.shape:
        raise ValueError('neighbor_valid must match node_index')
    conductance = np.broadcast_to(np.asarray(conductance, dtype=dtype), node_index.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not np.isfinite(dt).all() or np.any(dt < 0):
        raise ValueError('dt must be finite and nonnegative')

    enabled = particles[..., None] & neighbor_valid & np.isfinite(conductance) & (conductance > 0)
    env, particle, slot = np.nonzero(enabled)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nodes.shape[1]):
        raise IndexError('active node index outside grid')
    keep = nodes[env, node]
    env, particle, slot, node = env[keep], particle[keep], slot[keep], node[keep]
    edge = env, particle, slot
    source = env, particle
    target = env, node
    coeff = conductance[edge]
    particle_sum = np.zeros_like(particle_temperature)
    grid_sum = np.zeros_like(grid_temperature)
    np.add.at(particle_sum, source, coeff)
    np.add.at(grid_sum, target, coeff)
    rate = particle_sum[source] / particle_capacity[source] + grid_sum[target] / grid_capacity[target]
    flow = np.zeros(node_index.shape, dtype=dtype)
    heat = np.zeros_like(flow)
    flow[edge] = coeff * (grid_temperature[target] - particle_temperature[source])
    heat[edge] = flow[edge] * np.minimum(dt[env], 1 / rate)
    particle_heat = heat.sum(axis=-1)
    grid_heat = np.zeros_like(grid_temperature)
    np.add.at(grid_heat, target, -heat[edge])
    return HeatExchange(flow, heat, particle_heat, grid_heat,
                        _advance(particle_temperature, particle_capacity, particle_heat),
                        _advance(grid_temperature, grid_capacity, grid_heat))
