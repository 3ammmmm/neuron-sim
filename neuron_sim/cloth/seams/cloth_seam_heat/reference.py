"""Conservative heat exchange between material points on cloth edges."""

from typing import NamedTuple

import numpy as np


class ClothSeamHeat(NamedTuple):
    point_temperature: np.ndarray
    point_power: np.ndarray
    point_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


def cloth_seam_heat(temperature, heat_capacity, edges, coordinate, length, resistance,
                    dt, active=True, failed=False) -> ClothSeamHeat:
    """Advance (env, node) temperatures with positive nodal capacities (J/K).

    Edges and coordinates follow cloth_seam: (seam, side, endpoint) and
    (seam, side). Effective length (m), line resistance (m K/W) and boolean
    masks broadcast to (env, seam); dt (s) broadcasts to (env,). Infinite
    resistance insulates. Point fields are (env, seam, side), positive power
    (W, at step start) and heat (J, integrated) flowing into that side.

    Each node shares capacity among its incident stitches in proportion
    to interpolation weight times conductance. Use the largest total
    conductance/capacity ratio among participating endpoints on each side
    to limit both sides together. Exponential relaxation is exact for an
    isolated pair of nodes; for a network this is a simultaneous local
    approximation, not a global matrix exponential.
    """
    temperature = np.asarray(temperature)
    dtype = temperature.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 temperature')
    if temperature.ndim != 2 or not np.all(np.isfinite(temperature)):
        raise ValueError('expected finite temperature (env, node)')
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (seam, 2, 2)')
    if np.any(edges < 0) or np.any(edges >= temperature.shape[1]):
        raise IndexError('cloth node index out of bounds')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    capacity = field(heat_capacity, temperature.shape)
    if not np.all(np.isfinite(capacity) & (capacity > 0)):
        raise ValueError('expected finite positive heat capacity')
    step = field(dt, temperature.shape[:1])[:, None]
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite nonnegative dt')
    fraction = field(coordinate, edges.shape[:2])
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('material coordinates must lie in [0, 1]')
    shape = (len(temperature), len(edges))
    active = np.broadcast_to(active, shape)
    failed = np.broadcast_to(failed, shape)
    if active.dtype != np.bool_ or failed.dtype != np.bool_:
        raise TypeError('expected boolean connection masks')
    connected = active & ~failed
    length = np.where(connected, field(length, shape), 0)
    resistance = np.where(connected, field(resistance, shape), 1)
    if not np.all(np.isfinite(length) & (length >= 0) & (resistance > 0)):
        raise ValueError('expected finite nonnegative length and positive resistance')

    weights = np.stack((1 - fraction, fraction), axis=-1)
    endpoints = temperature[:, edges]
    start, end = endpoints[..., 0], endpoints[..., 1]
    points = np.where(fraction == 1, end, start + fraction * (end - start))
    conductance = length / resistance
    power = conductance * (points[..., 1] - points[..., 0])
    incident = np.zeros_like(temperature)
    np.add.at(incident, (slice(None), edges), conductance[..., None, None] * weights)
    rates = (incident / capacity)[:, edges]
    rate = np.where(weights > 0, rates, 0).max(axis=-1).sum(axis=-1)
    duration = np.divide(-np.expm1(-step * rate), rate, out=np.zeros_like(rate), where=rate > 0)
    point_power = np.stack((power, -power), axis=-1)
    point_heat = point_power * duration[..., None]
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), edges), weights * point_heat[..., None])
    updated = temperature + node_heat / capacity
    return ClothSeamHeat(points, point_power, point_heat, node_heat, updated)
