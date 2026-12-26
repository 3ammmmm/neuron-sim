"""Surface line exchange and isolated resistive tetrahedron/cable links."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.fem_cable_heat.static import BINDING, Quadrature


class SurfaceHeat(NamedTuple):
    valid: np.ndarray
    length: np.ndarray
    fem_point_temperature: np.ndarray
    cable_point_temperature: np.ndarray
    heat_rate: np.ndarray
    exchange_heat: np.ndarray
    fem_heat: np.ndarray
    cable_heat: np.ndarray
    fem_fixed_heat: np.ndarray
    cable_fixed_heat: np.ndarray
    boundary_heat: np.ndarray
    fem_temperature: np.ndarray
    cable_temperature: np.ndarray


assert SurfaceHeat._fields == BINDING.writes


class FemCableHeat(NamedTuple):
    fem_point_temperature: np.ndarray
    cable_point_temperature: np.ndarray
    exchange_heat: np.ndarray
    fem_heat: np.ndarray
    cable_heat: np.ndarray
    fem_fixed_heat: np.ndarray
    cable_fixed_heat: np.ndarray
    boundary_heat: np.ndarray
    fem_temperature: np.ndarray
    cable_temperature: np.ndarray


def _mask(value, shape):
    mask = np.broadcast_to(value, shape)
    if mask.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    return mask


def _inverse(temperature, capacity, fixed):
    capacity = np.broadcast_to(np.asarray(capacity, dtype=temperature.dtype), temperature.shape)
    if not np.all(np.isfinite(capacity) & (capacity > 0)):
        raise ValueError('expected finite positive nodal capacities')
    return np.where(_mask(fixed, temperature.shape), 0, 1 / capacity)


def _sample(temperature, capacity, fixed, nodes, weights):
    inverse = _inverse(temperature, capacity, fixed)
    point = np.sum(temperature[:, nodes] * weights, axis=-1)
    response = np.sum(inverse[:, nodes] * weights**2, axis=-1)
    return point, response, inverse


def _advance(temperature, inverse, nodes, weights, heat):
    load = np.zeros_like(temperature)
    np.add.at(load, (slice(None), nodes), heat[..., None] * weights)
    reaction = np.where(inverse == 0, -load, 0)
    updated = temperature.copy()
    np.add(temperature, load * inverse, out=updated, where=(inverse != 0) & (load != 0))
    return load, reaction, updated


def _interpolate(temperature, nodes, basis, valid):
    values = temperature[:, nodes]
    delta = values[..., 1:] - values[..., :1]
    return np.where(valid, values[..., 0] + (delta * basis[:, 1:]).sum(-1), 0)


def surface_heat(points: Quadrature, fem_position, cable_position, fem_temperature, fem_capacity,
                 cable_temperature, cable_capacity, conductivity, dt, *, active=True, fem_fixed=False,
                 cable_fixed=False) -> SurfaceHeat:
    """Explicit line exchange, positive from FEM to cable, sampled before any update.

    Positions (env, node, 3) and temperatures (env, node) share precision.
    Conductivity per current cable length and active broadcast to (env, link).
    The moving face carries material weights, not an extra area factor.
    Collapsed faces/edges and disabled points have zero point outputs.
    Heat rate includes quadrature length; exchange_heat also includes dt.
    Fixed heat is the external supply cancelling each constrained load.
    """
    dtype = fem_temperature.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (cable_temperature, fem_position, cable_position)
    ):
        raise TypeError('expected matching float32 or float64 fields')
    if fem_temperature.ndim != 2 or cable_temperature.shape != (len(fem_temperature), points.nnode):
        raise ValueError('expected matching (env, node) states and cable topology')
    for position, temperature in ((fem_position, fem_temperature), (cable_position, cable_temperature)):
        if position.shape != (*temperature.shape, 3):
            raise ValueError('expected (env, node, 3) positions')
        if not np.isfinite(position).all() or not np.isfinite(temperature).all():
            raise ValueError('expected finite positions and temperatures')
    if np.any(points.faces >= fem_temperature.shape[1]):
        raise ValueError('face index outside FEM state')
    shape = (len(fem_temperature), points.nlink)
    enabled = _mask(active, shape)[:, points.link]
    coefficient = np.broadcast_to(np.asarray(conductivity, dtype=dtype), shape)[:, points.link]
    step = np.asarray(dt, dtype=dtype)
    if step.ndim == 1:
        step = step[:, None]
    step = np.broadcast_to(step, (shape[0], 1))
    for value in (step, coefficient[enabled]):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative dt and conductivity')

    first, second, third = fem_position[:, points.faces].transpose(2, 0, 1, 3)
    normal = np.cross(second - first, third - first)
    start, end = cable_position[:, points.edges].transpose(2, 0, 1, 3)
    span = np.linalg.norm(end - start, axis=-1)
    valid = enabled & (span > 0) & np.any(normal != 0, axis=-1)
    length = np.where(valid, span * points.fraction.astype(dtype), 0)
    bary, linear = points.bary.astype(dtype), points.linear.astype(dtype)
    fem_point = _interpolate(fem_temperature, points.faces, bary, valid)
    cable_point = _interpolate(cable_temperature, points.edges, linear, valid)
    rate = length * np.where(valid, coefficient, 0) * (fem_point - cable_point)
    exchange = rate * step
    fem, fem_reaction, fem_next = _advance(
        fem_temperature, _inverse(fem_temperature, fem_capacity, fem_fixed), points.faces, bary, -exchange)
    cable, cable_reaction, cable_next = _advance(
        cable_temperature, _inverse(cable_temperature, cable_capacity, cable_fixed), points.edges, linear, exchange)
    boundary = fem_reaction.sum(axis=1) + cable_reaction.sum(axis=1)
    return SurfaceHeat(valid, length, fem_point, cable_point, rate, exchange, fem, cable, fem_reaction,
                       cable_reaction, boundary, fem_next, cable_next)


def run(tets, owner, weights, edges, segment, fraction, resistance,
        fem_temperature, fem_capacity, cable_temperature, cable_capacity, dt, *,
        connected=True, fem_fixed=False, cable_fixed=False) -> FemCableHeat:
    """Solve each isolated link at frame entry, then sum all nodal heat once.

    Static owner, segment and fraction have shape (link,); fraction runs from
    edge start to end. Weights (link, 4) follow local tet order. Temperatures
    are (env, node); capacities and fixed masks broadcast to that shape.
    Resistance and connected broadcast to (env, link); dt is scalar, (env,)
    or (env, 1). Positive infinity is an open circuit.

    Positive exchange flows from FEM to cable. A unit of heat scattered with
    weights w changes the sampled temperature by sum(w**2 / C) on free nodes.
    Fixed nodes retain their input temperatures; boundary_heat is the net
    thermostat heat supplied to the system, not included in the nodal loads.
    """
    dtype = fem_temperature.dtype
    if dtype not in (np.float32, np.float64) or cable_temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 temperatures')
    if fem_temperature.ndim != 2 or cable_temperature.ndim != 2 or len(fem_temperature) != len(cable_temperature):
        raise ValueError('expected (env, node) temperatures with matching environment counts')
    if not np.isfinite(fem_temperature).all() or not np.isfinite(cable_temperature).all():
        raise ValueError('expected finite temperatures')

    tets, owner, edges, segment = map(np.asarray, (tets, owner, edges, segment))
    if tets.ndim != 2 or tets.shape[1] != 4 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError('expected (tet, 4) and (edge, 2) topology')
    if owner.ndim != 1 or owner.shape != segment.shape:
        raise ValueError('expected one tet and edge per link')
    for indices, size in ((tets, fem_temperature.shape[1]), (edges, cable_temperature.shape[1]),
                          (owner, len(tets)), (segment, len(edges))):
        if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= size):
            raise ValueError('invalid thermal link indices')
    if any(np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0) for nodes in (tets, edges)):
        raise ValueError('expected distinct nodes within each element')
    weights = np.asarray(weights, dtype=dtype)
    fraction = np.asarray(fraction, dtype=dtype)
    if weights.shape != (len(owner), 4) or not np.all(weights >= 0) or not np.all(
        np.abs(weights.sum(axis=1) - 1) <= 8 * np.finfo(dtype).eps
    ):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    if fraction.shape != owner.shape or not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected one fraction in [0, 1] per link')
    linear = np.stack((1 - fraction, fraction), axis=1)
    shape = (len(fem_temperature), len(owner))
    resistance = np.broadcast_to(np.asarray(resistance, dtype=dtype), shape)
    step = np.asarray(dt, dtype=dtype)
    if step.ndim == 1:
        step = step[:, None]
    step = np.broadcast_to(step, (shape[0], 1))
    if not np.all(resistance > 0) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected positive resistance and finite nonnegative dt')

    corners, ends = tets[owner], edges[segment]
    fem_point, fem_rate, fem_inv = _sample(fem_temperature, fem_capacity, fem_fixed, corners, weights)
    cable_point, cable_rate, cable_inv = _sample(cable_temperature, cable_capacity, cable_fixed, ends, linear)
    rate = fem_rate + cable_rate
    exposure = np.where(_mask(connected, shape), step / resistance, 0)
    factor = np.divide(-np.expm1(-rate * exposure), rate, out=exposure.copy(), where=rate > 0)
    exchange = (fem_point - cable_point) * factor
    fem, fem_reaction, fem_next = _advance(fem_temperature, fem_inv, corners, weights, -exchange)
    cable, cable_reaction, cable_next = _advance(cable_temperature, cable_inv, ends, linear, exchange)
    boundary = fem_reaction.sum(axis=1) + cable_reaction.sum(axis=1)
    return FemCableHeat(fem_point, cable_point, exchange, fem, cable, fem_reaction, cable_reaction,
                        boundary, fem_next, cable_next)
