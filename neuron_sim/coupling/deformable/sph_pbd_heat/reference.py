"""Batched heat exchange between SPH particles and moving PBD nodes."""

import numpy as np


def _endpoints(points, temperature, heat_capacity, valid, fixed):
    temperature = np.asarray(temperature, dtype=points.dtype)
    capacity = np.asarray(heat_capacity, dtype=points.dtype)
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if not temperature.shape == capacity.shape == valid.shape == fixed.shape == points.shape[:2]:
        raise ValueError('endpoint fields must match their position batch and count')
    active = valid & np.isfinite(points).all(axis=-1) & np.isfinite(temperature)
    active &= np.isfinite(capacity) & (capacity > 0)
    inverse = np.zeros_like(capacity)
    np.divide(1, capacity, out=inverse, where=active & ~fixed)
    return temperature, active, fixed, inverse


def _recover(temperature, fixed, inverse, rate, step):
    heat = step * rate
    updated = temperature.copy()
    moving = (inverse > 0) & (heat != 0)
    updated[moving] += heat[moving] * inverse[moving]
    return updated, np.where(fixed, heat, 0)


def sph_pbd_heat(pos, temperature, heat_capacity, valid, fixed, smoothing_length,
                 position, node_temperature, node_heat_capacity, node_valid, node_fixed, conductance, dt):
    """Advance both temperature fields synchronously from current geometry.

    pos (E,N,3) sets precision; position (E,M,3) holds PBD nodes. Fields
    match their first two axes. Current SPH radii broadcast to (E,N).
    Nonfinite endpoints, nonpositive radii or capacities (J/K) are inactive.
    Peak conductance (W/K) and dt (s) are nonnegative scalars or (E,).

    Each (E,N,M) edge inside h has G = conductance * (1-r²/h²)³.
    With load = dt * sum(G) / C per free endpoint (zero for thermostats),
    divide G by max(1, load_i + load_j). This caps a single pair at
    equilibrium and bounds the total explicit mixing fraction at each end.
    pair_heat_rate is positive into SPH (W); fixed_heat and node_fixed_heat
    are positive for energy absorbed by the respective reservoirs (J).
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    position = np.asarray(position, dtype=pos.dtype)
    if position.ndim != 3 or position.shape[-1] != 3 or len(position) != len(pos):
        raise ValueError('expected position (env, node, 3)')
    temperature, active, fixed, inverse = _endpoints(pos, temperature, heat_capacity, valid, fixed)
    node_temperature, node_active, node_fixed, node_inverse = _endpoints(
        position, node_temperature, node_heat_capacity, node_valid, node_fixed)
    radius = np.broadcast_to(np.asarray(smoothing_length, dtype=pos.dtype), active.shape)
    active &= np.isfinite(radius) & (radius > 0)
    peak, step = (np.asarray(value, dtype=pos.dtype) for value in (conductance, dt))
    for value in (peak, step):
        if value.shape not in ((), (len(pos),)) or not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative scalar or (env,) conductance and dt')
    step = step.reshape(-1, 1)

    neighbors = active[:, :, None] & node_active[:, None, :]
    delta = np.zeros((*neighbors.shape, 3), dtype=pos.dtype)
    np.subtract(pos[:, :, None], position[:, None], out=delta, where=neighbors[..., None])
    distance2 = np.sum(delta * delta, axis=-1)
    radius2 = np.square(np.where(active, radius, 1))[:, :, None]
    neighbors &= distance2 < radius2
    weight = np.zeros_like(distance2)
    np.divide(radius2 - distance2, radius2, out=weight, where=neighbors)
    weight = weight * weight * weight
    coupling = peak.reshape(-1, 1, 1) * weight
    load = step * coupling.sum(axis=2) * inverse
    node_load = step * coupling.sum(axis=1) * node_inverse
    limit = np.maximum(1, load[:, :, None] + node_load[:, None, :])
    difference = np.zeros_like(weight)
    np.subtract(node_temperature[:, None], temperature[:, :, None], out=difference, where=neighbors)
    pair_heat_rate = (coupling / limit) * difference
    heat_rate = pair_heat_rate.sum(axis=2)
    node_heat_rate = -pair_heat_rate.sum(axis=1)
    updated, fixed_heat = _recover(temperature, fixed, inverse, heat_rate, step)
    node_updated, node_fixed_heat = _recover(node_temperature, node_fixed, node_inverse, node_heat_rate, step)
    return dict(neighbor_valid=neighbors, weight=weight, pair_heat_rate=pair_heat_rate,
                heat_rate=heat_rate, node_heat_rate=node_heat_rate, temperature=updated,
                node_temperature=node_updated, fixed_heat=fixed_heat, node_fixed_heat=node_fixed_heat)
