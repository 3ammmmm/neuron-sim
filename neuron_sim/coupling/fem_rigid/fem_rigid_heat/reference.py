"""Finite-resistance exchange between moving FEM faces and rigid reservoirs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh


class FemRigidHeat(NamedTuple):
    position: np.ndarray
    area: np.ndarray
    surface_temperature: np.ndarray
    contact_heat: np.ndarray
    nodal_heat: np.ndarray
    body_heat: np.ndarray
    external_heat: np.ndarray
    temperature: np.ndarray
    body_temperature: np.ndarray


def fem_rigid_heat(
    reference, tets, current, temperature, nodal_capacity, body_temperature, body_capacity,
    face_id, weights, body_id, resistance, dt, *, area_fraction=1, active=True, body_fixed=False,
) -> FemRigidHeat:
    """Integrate the coupled thermal network with geometry frozen over dt.

    Each record selects a fem_boundary_mesh face and a body. weights (contact, 3)
    follow the oriented face. area_fraction, areal resistance and active broadcast
    to (env, contact); dt is scalar or (env,). Temperatures are (env, node) and
    (env, body); lumped capacities and body_fixed broadcast to the matching side.

    Position, patch area and interpolated temperature are pre-step values even
    for disabled records. Contact heat enters the FEM. body_heat includes the
    exchange at fixed bodies; external_heat is the per-body thermostat reaction.
    The last two fields are the updated temperatures. The sqrt-conductance
    scaled temperature gaps obey a symmetric decay system; integrate its
    modes over the step, including constant modes for zero decay rates.
    """
    mesh = fem_boundary_mesh(reference, tets, current)
    dtype = reference.dtype
    nenv, nnode = current.shape[:2]
    if temperature.shape != (nenv, nnode) or body_temperature.ndim != 2 or len(body_temperature) != nenv:
        raise ValueError('expected temperatures (env, node) and (env, body)')
    if temperature.dtype != dtype or body_temperature.dtype != dtype:
        raise TypeError('temperatures must match coordinate dtype')
    nbody = body_temperature.shape[1]
    face_id, body_id = np.asarray(face_id), np.asarray(body_id)
    if face_id.ndim != 1 or body_id.shape != face_id.shape:
        raise ValueError('expected one face and body index per contact')
    for indices, size in ((face_id, len(mesh.faces)), (body_id, nbody)):
        if indices.dtype.kind not in 'iu':
            raise TypeError('expected integer indices')
        if np.any(indices < 0) or np.any(indices >= size):
            raise IndexError('contact index out of bounds')
    count = len(face_id)
    weights = np.asarray(weights, dtype=dtype)
    if weights.shape != (count, 3) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError('expected nonnegative finite weights (contact, 3)')
    total = weights.sum(axis=1, keepdims=True)
    if np.any(abs(total - 1) > 8 * np.finfo(dtype).eps):
        raise ValueError('face weights must sum to one')
    weights = weights / total

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    shape = (nenv, count)
    active = np.broadcast_to(active, shape)
    body_fixed = np.broadcast_to(body_fixed, body_temperature.shape)
    if active.dtype != np.bool_ or body_fixed.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    resistance = field(resistance, shape)
    fraction = field(area_fraction, shape)
    dt = field(dt, (nenv,))
    nodal_capacity = field(nodal_capacity, temperature.shape)
    body_capacity = field(body_capacity, body_temperature.shape)
    if not all(np.isfinite(value).all() for value in (
        temperature, body_temperature, nodal_capacity, body_capacity, resistance, fraction, dt,
    )):
        raise ValueError('expected finite thermal inputs')
    if np.any(resistance <= 0) or np.any(dt < 0) or np.any((fraction < 0) | (fraction > 1)):
        raise ValueError('expected positive resistance, nonnegative dt and area fraction in [0, 1]')
    if np.any(nodal_capacity <= 0) or np.any(body_capacity <= 0):
        raise ValueError('expected positive lumped capacities')

    nodes = mesh.faces[face_id]
    position = np.einsum('ecij,ci->ecj', current[:, nodes], weights)
    area = mesh.area[:, face_id] * fraction
    local = temperature[:, nodes]
    surface = local[..., 0] + np.einsum('eci,ci->ec', local[..., 1:] - local[..., :1], weights[:, 1:])
    root = np.sqrt(np.where(active, area / resistance, 0))
    incidence = np.zeros((count, nnode + nbody), dtype=dtype)
    rows = np.arange(count)
    incidence[rows[:, None], nodes] = weights
    incidence[rows, nnode + body_id.astype(np.intp)] = -1
    inverse = np.concatenate((1 / nodal_capacity, np.where(body_fixed, 0, 1 / body_capacity)), axis=1)

    scaled = root[..., None] * incidence
    decay = (scaled * inverse[:, None, :]) @ scaled.swapaxes(1, 2)
    rates, modes = np.linalg.eigh(decay)
    rates = np.maximum(rates, 0)
    integral = np.broadcast_to(dt[:, None], shape).copy()
    np.divide(-np.expm1(-rates * dt[:, None]), rates, out=integral, where=rates > 0)
    gap = root * (body_temperature[:, body_id] - surface)
    initial = np.einsum('eij,ei->ej', modes, gap)
    contact_heat = root * np.einsum('eij,ej->ei', modes, integral * initial)
    exchange = contact_heat @ incidence
    nodal_heat, body_heat = exchange[:, :nnode], exchange[:, nnode:]
    external_heat = np.where(body_fixed, -body_heat, 0)
    updated = np.where(nodal_heat == 0, temperature, temperature + nodal_heat / nodal_capacity)
    bodies = np.where(body_fixed | (body_heat == 0), body_temperature, body_temperature + body_heat / body_capacity)
    return FemRigidHeat(position, area, surface, contact_heat, nodal_heat, body_heat, external_heat, updated, bodies)
