"""Explicit heat exchange across pre-bound, opening FEM interfaces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_interface_heat.reference import _update


class BoundHeatSide(NamedTuple):
    """Node IDs (pair, local) or (env, pair, local); all -1 means unbound.

    Barycentric weights broadcast to (env, pair, local). Lumped capacities
    broadcast to the initial temperature field (env, node).
    """

    nodes: np.ndarray
    weights: np.ndarray
    temperature: np.ndarray
    capacity: np.ndarray


class FemOpenInterfaceHeat(NamedTuple):
    point_temperature_a: np.ndarray
    point_temperature_b: np.ndarray
    effective_area: np.ndarray
    conductance: np.ndarray
    pair_heat: np.ndarray
    nodal_heat_a: np.ndarray
    nodal_heat_b: np.ndarray
    temperature_a: np.ndarray
    temperature_b: np.ndarray


def _sample(side):
    temperature = side.temperature
    if temperature.ndim != 2 or not np.isfinite(temperature).all():
        raise ValueError('expected finite temperature (env, node)')
    nodes = np.asarray(side.nodes)
    if nodes.ndim not in (2, 3) or not nodes.shape[-1] or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer point bindings with a nonempty local axis')
    shape = (len(temperature), *nodes.shape[-2:])
    nodes = np.broadcast_to(nodes, shape)
    bound = ~np.all(nodes == -1, axis=-1)
    if np.any((nodes < 0) & bound[..., None]) or np.any(nodes >= temperature.shape[1]):
        raise IndexError('interface node out of range')
    dtype = temperature.dtype
    weights = np.broadcast_to(np.asarray(side.weights, dtype), shape)
    if not temperature.shape[1]:
        return np.zeros(bound.shape, dtype), bound, nodes[..., :0], weights[..., :0]
    weights = np.where(bound[..., None], weights, 0)
    if not np.all((weights >= 0) & (weights <= 1)) or np.any(abs(weights.sum(-1) - bound) > 4 * np.finfo(dtype).eps):
        raise ValueError('expected barycentric weights summing to one')
    nodes = np.where(bound[..., None], nodes, 0)
    values = temperature[np.arange(len(temperature))[:, None, None], nodes]
    base = values[..., 0]
    point = base + ((values - base[..., None]) * weights).sum(-1)
    return np.where(bound, point, 0), bound, nodes, weights


def fem_open_interface_heat(
    side_a: BoundHeatSide, side_b: BoundHeatSide, opening, damage, area, resistance, dt, *, cutoff, residual=0,
) -> FemOpenInterfaceHeat:
    """Advance both sides from the same initial state; positive pair heat flows A to B.

    Pair fields broadcast to (env, pair); dt broadcasts to (env,). The engaged
    fraction falls linearly from one at nonpositive opening to zero at cutoff.
    Within it, intact and damaged patches conduct in parallel: the latter
    retain a fraction residual of the intact conductance per area (1/resistance,
    W/(m² K)). Reclosure restores area, not lost bonds. Damage history is an
    input, not evolved here. Infinite resistance insulates the pair.
    """
    dtype = side_a.temperature.dtype
    if dtype not in (np.float32, np.float64) or side_b.temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 temperatures')
    point_a, bound_a, nodes_a, weights_a = _sample(side_a)
    point_b, bound_b, nodes_b, weights_b = _sample(side_b)
    if point_a.shape != point_b.shape:
        raise ValueError('expected matching environment and pair counts')

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype), point_a.shape)

    opening, cutoff, area = field(opening), field(cutoff), field(area)
    damage, residual, resistance = field(damage), field(residual), field(resistance)
    dt = np.broadcast_to(np.asarray(dt, dtype), (len(point_a),))
    if not np.all(np.isfinite(opening) & np.isfinite(cutoff) & (cutoff > 0)):
        raise ValueError('expected finite opening and finite positive cutoff')
    if not np.all((damage >= 0) & (damage <= 1) & (residual >= 0) & (residual <= 1)):
        raise ValueError('expected damage and residual in [0, 1]')
    if not np.all(np.isfinite(area) & (area >= 0) & (resistance > 0)):
        raise ValueError('expected finite nonnegative area and positive resistance')
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite nonnegative dt')

    overlap = (cutoff - np.clip(opening, 0, cutoff)) / cutoff
    effective_area = np.where(bound_a & bound_b, area * overlap, 0)
    conductance = effective_area * ((1 - damage) + damage * residual) / resistance
    heat = dt[:, None] * conductance * (point_a - point_b)
    nodal_a, updated_a = _update(side_a, nodes_a, weights_a, -heat)
    nodal_b, updated_b = _update(side_b, nodes_b, weights_b, heat)
    return FemOpenInterfaceHeat(point_a, point_b, effective_area, conductance, heat,
                                nodal_a, nodal_b, updated_a, updated_b)
