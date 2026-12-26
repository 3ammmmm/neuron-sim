"""Grey-body radiation on the current lateral surface of cable segments."""

from typing import NamedTuple

import numpy as np


class CableRadiation(NamedTuple):
    area: np.ndarray
    zone_power: np.ndarray
    endpoint_power: np.ndarray
    node_heat: np.ndarray
    external_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


def run(position, edges, radius, temperature, emissivity, radiation_temperature,
        visibility, heat_capacity, dt, fixed=False) -> CableRadiation:
    """Advance nodal temperatures (E,N) in K from positions (E,N,3) in m.

    Edges (S,2) are shared. Radius (m) and emissivity broadcast to (E,S);
    explicit rank-three emissivity may vary by zone (E,S,Z). Surroundings
    temperatures (K) have shape (Z,) or (E,Z), or scalar for one zone.
    Visibility (E,S,Z) gives fractions of the full circumference; missing
    fractions exchange nothing. All zone fields support broadcasting.

    Area (E,S) excludes end caps. Zone (E,S,Z) and endpoint (E,S,2) powers
    are positive into the cable (W). Over dt (s, scalar or E by 1), node_heat
    (E,N) includes held shares; external_heat (E,Z) is gained by each zone.
    Fixed and zero-capacity nodes transfer their shares to boundary_heat
    (E,N) without changing temperature. Heat is in J, capacity in J/K.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected position (env, node, 3) and temperature (env, node)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (segment, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    if not np.isfinite(position).all():
        raise ValueError('expected finite positions')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def nonnegative(value, shape):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative thermal inputs and radii')
        return field

    segments = (len(position), len(edges))
    ambient = np.atleast_1d(radiation_temperature)
    zones = (*segments, ambient.shape[-1])
    ambient = nonnegative(ambient, (len(position), zones[-1]))[:, None, :]
    visibility = nonnegative(visibility, zones)
    if np.any(visibility.sum(axis=-1) > 1):
        raise ValueError('visible fractions must sum to at most one')
    if np.ndim(emissivity) < 3:
        emissivity = nonnegative(emissivity, segments)[..., None]
    else:
        emissivity = nonnegative(emissivity, zones)
    if np.any(emissivity > 1):
        raise ValueError('emissivity must not exceed one')
    radius = nonnegative(radius, segments)
    temperature = nonnegative(temperature, temperature.shape)
    capacity = nonnegative(heat_capacity, temperature.shape)
    dt = nonnegative(dt, (len(position), 1))

    start, end = edges.T
    length = np.linalg.norm(position[:, end] - position[:, start], axis=-1)
    area = (2 * np.pi) * radius * length
    coefficient = 5.670374419e-8 * area[..., None] * emissivity * visibility
    zone_power = np.zeros(zones, dtype=dtype)
    endpoint_power = np.zeros((*segments, 2), dtype=dtype)
    left = temperature[:, start, None]
    gradient = temperature[:, end, None] - left
    offset = (3 / 5)**0.5 / 2
    for fraction, weight in ((0.5 - offset, 5 / 18), (0.5, 4 / 9), (0.5 + offset, 5 / 18)):
        sample = left + fraction * gradient
        difference = (ambient - sample) * (ambient + sample) * (ambient**2 + sample**2)
        power = weight * coefficient * difference
        zone_power += power
        total = power.sum(axis=-1)
        endpoint_power[..., 0] += (1 - fraction) * total
        endpoint_power[..., 1] += fraction * total

    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), edges), endpoint_power * dt[..., None])
    external_heat = -dt * zone_power.sum(axis=1)
    held = fixed | (capacity == 0)
    boundary_heat = np.where(held, node_heat, 0)
    updated = temperature + np.divide(node_heat, capacity, out=np.zeros_like(node_heat), where=~held)
    if not np.all(np.isfinite(updated) & (updated >= 0)):
        raise ValueError('invalid absolute temperature after radiation step')
    return CableRadiation(area, zone_power, endpoint_power, node_heat, external_heat, boundary_heat, updated)
