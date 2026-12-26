"""Conservative heat exchange between paired tetrahedral boundary samples."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.core.fem_embedded_surface.reference import _bind


class InterfaceSide(NamedTuple):
    """One reference point and boundary face ID per pair, in fem_boundary_mesh order.

    position is (env, node, 3), temperature is (env, node). Lumped capacity
    broadcasts to temperature. fraction is the assigned share of each face
    (pair,), defaulting to equal shares among its bound samples.
    """

    reference: np.ndarray
    tets: np.ndarray
    points: np.ndarray
    face: np.ndarray
    position: np.ndarray
    temperature: np.ndarray
    capacity: np.ndarray
    fraction: np.ndarray | None = None


class FemInterfaceHeat(NamedTuple):
    point_temperature_a: np.ndarray
    point_temperature_b: np.ndarray
    effective_area: np.ndarray
    pair_heat: np.ndarray
    nodal_heat_a: np.ndarray
    nodal_heat_b: np.ndarray
    temperature_a: np.ndarray
    temperature_b: np.ndarray


def _sample(side):
    mesh = fem_boundary_mesh(side.reference, side.tets, side.position)
    dtype = side.reference.dtype
    if side.points.dtype != dtype or side.temperature.dtype != dtype:
        raise TypeError('points and temperature must match reference dtype')
    if side.temperature.shape != side.position.shape[:2] or not np.isfinite(side.temperature).all():
        raise ValueError('expected finite temperature (env, node)')
    face = side.face
    if face.ndim != 1 or face.dtype.kind not in 'iu' or side.points.shape != (len(face), 3):
        raise ValueError('expected integer face (pair,) and points (pair, 3)')
    if np.any(face < 0) or np.any(face >= len(mesh.faces)):
        raise IndexError('boundary face out of bounds')
    element = mesh.owner[face]
    owner, weights = _bind(side.reference, side.tets, side.points, element[:, None])
    nodes = side.tets[element]
    opposite = nodes == mesh.opposite[face, None]
    valid = (owner >= 0) & (weights[opposite] <= 8 * np.finfo(dtype).eps)
    weights[opposite | ~valid[:, None]] = 0
    np.divide(weights, weights.sum(axis=1, keepdims=True), out=weights, where=valid[:, None])
    base = side.temperature[:, mesh.faces[face, 0]]
    point = base + ((side.temperature[:, nodes] - base[..., None]) * weights).sum(axis=2)
    point[:, ~valid] = 0
    if side.fraction is None:
        counts = np.bincount(face[valid].astype(np.intp), minlength=len(mesh.faces))
        fraction = 1 / np.maximum(counts[face], 1).astype(dtype)
    else:
        fraction = np.broadcast_to(np.asarray(side.fraction, dtype), face.shape)
        if not np.all((fraction >= 0) & (fraction <= 1)):
            raise ValueError('expected face fractions in [0, 1]')
    return point, mesh.area[:, face] * fraction * valid, nodes, weights


def _update(side, nodes, weights, heat):
    updated = side.temperature.copy()
    capacity = np.broadcast_to(np.asarray(side.capacity, updated.dtype), updated.shape)
    nodal = np.zeros_like(updated)
    env = np.arange(len(updated))[:, None, None]
    np.add.at(nodal, (env, nodes), heat[..., None] * weights)
    changed = nodal != 0
    if not np.isfinite(capacity).all() or np.any(capacity < 0) or np.any(changed & (capacity == 0)):
        raise ValueError('expected positive nodal capacity wherever heat is exchanged')
    updated[changed] += nodal[changed] / capacity[changed]
    return nodal, updated


def fem_interface_heat(
    side_a: InterfaceSide, side_b: InterfaceSide, resistance, dt, *, active=True,
) -> FemInterfaceHeat:
    """Exchange heat once, explicitly, using both initial temperature fields.

    Resistance (K m²/W, positive or +inf for insulation) and boolean active
    broadcast to (env, pair); dt broadcasts to (env,). Effective area is the
    smaller current patch area, zero for inactive or unbound pairs. Points
    outside their declared face sample zero. Pair heat (J) is positive A to B;
    nodal heat is positive inward. Only the interface contributes to this step.
    """
    dtype = side_a.reference.dtype
    if side_b.reference.dtype != dtype:
        raise TypeError('both meshes must share a dtype')
    point_a, area_a, nodes_a, weights_a = _sample(side_a)
    point_b, area_b, nodes_b, weights_b = _sample(side_b)
    if point_a.shape != point_b.shape:
        raise ValueError('both sides must share environment and pair counts')
    active = np.broadcast_to(active, point_a.shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    resistance = np.broadcast_to(np.asarray(resistance, dtype), point_a.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype), (len(point_a),))
    if not np.all(resistance > 0) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected positive resistance and finite nonnegative dt')
    area = np.where(active, np.minimum(area_a, area_b), 0)
    heat = dt[:, None] * area * (point_a - point_b) / resistance
    nodal_a, updated_a = _update(side_a, nodes_a, weights_a, -heat)
    nodal_b, updated_b = _update(side_b, nodes_b, weights_b, heat)
    return FemInterfaceHeat(point_a, point_b, area, heat, nodal_a, nodal_b, updated_a, updated_b)
