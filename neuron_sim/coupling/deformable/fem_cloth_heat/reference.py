"""Conservative heat exchange at paired material samples on two surfaces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.fem_cloth_heat.static import BINDING as BINDING
from neuron_sim.primitives.vector_math.reference import norm


class HeatSide(NamedTuple):
    area: np.ndarray
    point_temperature: np.ndarray
    point_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


class FixedHeatSide(NamedTuple):
    area: np.ndarray
    point_temperature: np.ndarray
    point_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    fixed_heat: np.ndarray


class FemClothHeat(NamedTuple):
    fem: HeatSide | FixedHeatSide
    cloth: HeatSide | FixedHeatSide
    valid: np.ndarray
    area: np.ndarray
    power: np.ndarray


def fem_cloth_heat(
    fem_position, fem_temperature, fem_nodes, fem_weights,
    cloth_position, cloth_temperature, cloth_nodes, cloth_weights,
    fem_capacity, cloth_capacity, conductance=None, dt=None, *,
    fem_fraction=None, cloth_fraction=None, joined=None, active=True, fem_embedding=None,
    reference_area=None, fem_reference_area=None, cloth_reference_area=None, resistance=None,
    fem_fixed=None, cloth_fixed=None,
) -> FemClothHeat:
    """Exchange heat over supplied correspondences, without contact search.

    Positions are (env, node, 3); temperatures and lumped capacities are
    (env, node), with capacities broadcastable. Each sample indexes one
    triangle per side (sample, 3), with barycentrics (env, sample, 3).
    For an embedded FEM triangle supply tet indices (sample, 4) and its
    three corners' tet barycentrics fem_embedding (sample, 3, 4).

    Sample parameters broadcast to (env, sample), dt is scalar or per env.
    Supply reference_area (quadrature), both side reference face areas and
    area-specific resistance for explicit exchange. Scale quadrature by the
    smaller current/reference ratio. Nonpositive or nonfinite parameters
    disable a pair. Boolean fixed masks broadcast to node temperatures;
    fixed_heat is external energy into held nodes, opposite to node_heat.
    Power is positive into FEM. No equilibration cap applies in this mode.

    Alternatively supply conductance for the legacy limited law. Fractions
    partition each current face among samples (caller supplies quadrature);
    joined scales the smaller of the two allocated areas. Side areas are
    full face areas. Inactive, unbound or collapsed pairs have zero fields.

    Conductance is per unit area. Power is positive into FEM, point_heat
    and node_heat are signed energies into each side. For trial conductances
    g = dt * area * conductance and interpolation matrices W, limit g_i by
    dividing by max(1, [sum_s W_s C_s^-1 W_s.T g]_i). This is the exact
    equilibration cap for one pair; for shared nodes the denominator counts
    all incident samples, so splitting a quadrature weight preserves heat.
    A contributing node with zero capacity blocks exchange for that pair.
    """
    dtype = fem_position.dtype
    nenv = len(fem_position)
    explicit = conductance is None
    parameters = (reference_area, fem_reference_area, cloth_reference_area, resistance)
    if explicit:
        if any(value is None for value in parameters):
            raise ValueError('expected quadrature area, both reference face areas and resistance')
        if any(value is not None for value in (fem_fraction, cloth_fraction, joined)):
            raise ValueError('fractions apply only to conductance')
    elif any(value is not None for value in (*parameters, fem_fixed, cloth_fixed)):
        raise ValueError('cannot mix conductance and reference-area inputs')
    fem_nodes, cloth_nodes = np.asarray(fem_nodes), np.asarray(cloth_nodes)
    width = 3 if fem_embedding is None else 4
    if fem_nodes.ndim != 2 or fem_nodes.shape[1] != width or cloth_nodes.shape != (len(fem_nodes), 3):
        raise ValueError('expected paired FEM and cloth surface rows')
    shape = (nenv, len(fem_nodes))
    valid = np.broadcast_to(active, shape).copy()
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    env = np.arange(nenv)[:, None, None]

    def field(value, target=shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), target)

    def barycentric(value, target):
        weights = field(value, target)
        total = weights.sum(-1)
        bound = (weights >= 0).all(-1) & (abs(total - 1) <= target[-1] * np.finfo(dtype).eps)
        return np.where(bound[..., None], weights, 0), bound

    def sample(position, temperature, nodes, weights, capacity, fixed, embedding=None):
        if position.shape != (*temperature.shape, 3) or temperature.ndim != 2 or len(temperature) != nenv:
            raise ValueError('expected (env, node, 3) positions and (env, node) temperatures')
        if dtype not in (np.float32, np.float64) or position.dtype != dtype or temperature.dtype != dtype:
            raise TypeError('expected matching float32 or float64 states')
        if nodes.dtype.kind not in 'iu':
            raise TypeError('expected integer node indices')
        capacity = field(capacity, temperature.shape)
        if not np.all(np.isfinite(capacity) & (capacity >= 0)):
            raise ValueError('expected finite nonnegative capacities')
        fixed = np.broadcast_to(False if fixed is None else fixed, temperature.shape)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')
        inside = ((nodes >= 0) & (nodes < position.shape[1])).all(-1)
        valid[:] &= inside
        indices = nodes[inside]

        def gather(values):
            result = np.zeros((nenv, *nodes.shape, *values.shape[2:]), dtype=values.dtype)
            result[:, inside] = values[:, indices]
            return result

        corners = gather(position)
        if explicit:
            finite = np.isfinite(corners).all(axis=(-1, -2))
            valid[:] &= finite
            corners[~finite] = 0
        bary, bound = barycentric(weights, (*shape, 3))
        valid[:] &= bound
        if embedding is not None:
            basis, bound = barycentric(embedding, (len(nodes), 3, 4))
            valid[:] &= bound.all(-1)
            corners = basis @ corners
            bary = (bary[..., None, :] @ basis)[..., 0, :]
        first, second, third = np.moveaxis(corners, 2, 0)
        area = 0.5 * norm(np.cross(second - first, third - first))
        valid[:] &= np.isfinite(area) & (area > 0)
        values = gather(temperature)
        if explicit:
            finite = np.isfinite(values).all(-1)
            valid[:] &= finite
            values[~finite] = 0
        anchor = values[..., 0]
        point = anchor + ((values - anchor[..., None]) * bary).sum(-1)
        local = gather(capacity)
        blocked = ((local == 0) & (bary > 0) & ~gather(fixed)).any(-1)
        if explicit:
            valid[:] &= ~blocked & np.isfinite(point)

        def scatter(amount):
            result = np.zeros_like(temperature)
            np.add.at(result, (env, indices), amount[:, inside, None] * bary[:, inside])
            return result

        def response(trial):
            load = gather(scatter(trial))
            return (bary * load / np.where(local > 0, local, 1)).sum(-1)

        def advance(heat):
            delta = scatter(heat)
            updated = temperature.copy()
            moving = ~fixed & (delta != 0)
            np.divide(delta, capacity, out=updated, where=moving)
            np.add(temperature, updated, out=updated, where=moving)
            side = HeatSide(np.where(valid, area, 0), np.where(valid, point, 0), heat, delta, updated)
            if explicit:
                return FixedHeatSide(*side, np.where(fixed, -delta, 0))
            return side

        return area, point, blocked, response, advance

    fem_area, fem_temp, fem_blocked, fem_response, advance_fem = sample(
        fem_position, fem_temperature, fem_nodes, fem_weights, fem_capacity, fem_fixed, fem_embedding)
    cloth_area, cloth_temp, cloth_blocked, cloth_response, advance_cloth = sample(
        cloth_position, cloth_temperature, cloth_nodes, cloth_weights, cloth_capacity, cloth_fixed)

    def coefficient(value, upper=np.inf):
        value = np.where(valid, field(1 if value is None else value), 0)
        if not np.all(np.isfinite(value) & (value >= 0) & (value <= upper)):
            raise ValueError('invalid interface coefficient or fraction')
        return value

    step = field(dt, (nenv,))[:, None] if np.ndim(dt) == 1 else field(dt, (nenv, 1))
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite nonnegative dt')
    if explicit:
        quadrature, fem_ref, cloth_ref, thermal = map(field, parameters)
        for value in (quadrature, fem_ref, cloth_ref, thermal):
            valid[:] &= np.isfinite(value) & (value > 0)
        fem_scale = np.divide(fem_area, fem_ref, out=np.zeros(shape, dtype), where=valid)
        cloth_scale = np.divide(cloth_area, cloth_ref, out=np.zeros(shape, dtype), where=valid)
        area = np.minimum(fem_scale, cloth_scale) * np.where(valid, quadrature, 0)
        gap = np.subtract(cloth_temp, fem_temp, out=np.zeros(shape, dtype), where=valid)
        power = area * gap / np.where(valid, thermal, 1)
        heat = step * power
        return FemClothHeat(advance_fem(heat), advance_cloth(-heat), valid, area, power)
    patch = np.minimum(fem_area * coefficient(fem_fraction, 1), cloth_area * coefficient(cloth_fraction, 1))
    area = np.where(valid, patch * coefficient(joined, 1), 0)
    rate = np.where(fem_blocked | cloth_blocked, 0, area * coefficient(conductance))
    trial = step * rate
    limit = np.maximum(1, fem_response(trial) + cloth_response(trial))
    power = rate / limit * np.where(rate > 0, cloth_temp - fem_temp, 0)
    heat = step * power
    return FemClothHeat(advance_fem(heat), advance_cloth(-heat), valid, area, power)
