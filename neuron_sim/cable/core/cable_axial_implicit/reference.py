"""Coupled backward Euler axial response with refreshed cable tangents."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableAxialImplicit(NamedTuple):
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _response(matrix, rhs, scale, eligible, unilateral):
    """Solve for T / sqrt(c + dt*k) with nonnegative unilateral unknowns.

    Start with the full system. Move toward each candidate only as far as
    the first unilateral bound. At a feasible minimum, a positive residual
    on a released row means its neighbours have pulled it taut again.
    """
    identity = np.eye(rhs.shape[1], dtype=rhs.dtype)
    active = eligible.copy()
    current = np.zeros_like(rhs)
    while True:
        system = identity + np.where(active[:, :, None] & active[:, None, :], matrix, 0)
        lower, failed = _chol.factor(system)
        if failed.any():
            raise ArithmeticError('nonpositive axial response pivot')
        candidate = _chol.solve(lower, np.where(active, rhs, 0))
        negative = unilateral & (candidate < 0)
        if negative.any():
            fraction = np.divide(current, current - candidate, where=negative, out=np.ones_like(rhs))
            distance = fraction.min(axis=1, keepdims=True)
            active &= ~(negative & (fraction == distance))
            current = np.where(active, current + distance * (candidate - current), 0)
            continue
        if np.array_equal(active, eligible):
            return scale * candidate
        residual = rhs - (matrix @ candidate[..., None])[..., 0]
        rejoin = eligible & ~active & (residual > 0)
        if not rejoin.any():
            return scale * candidate
        current = candidate
        active |= rejoin


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
        iterations=3, tension_only=False, fixed=False, moving=False) -> CableAxialImplicit:
    """Return one step from (nenv, nnode, 3) states and static (nedge, 2) edges.

    Node and edge data broadcast to their respective batch tables, force to
    position, dt to (nenv, 1). Fixed and zero-weight nodes keep both inputs;
    moving supports translate at prescribed velocity instead. All supports
    contribute their supplied velocity to damping and balance total load.

    Round one samples input geometry. Each round freezes the trial tangent J,
    excludes collapsed and geometrically slack unilateral rows, and solves
    T = k*(J*x_next - rest) + c*J*v_next. Released rows may rejoin next round.
    Always rebuild velocity from the entry momentum and position from the
    entry position and new velocity. Only the last round and its loads commit.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    edges = np.asarray(edges)
    nenv, nnode = position.shape[:2]
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    edge_shape = (nenv, len(edges))
    fixed, moving = (np.broadcast_to(mask, position.shape[:2]) for mask in (fixed, moving))
    tension_only = np.broadcast_to(tension_only, edge_shape)
    if any(mask.dtype != np.bool_ for mask in (fixed, moving, tension_only)) or np.any(fixed & moving):
        raise ValueError('expected boolean masks and disjoint fixed and moving supports')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), position.shape[:2])
    rest, stiffness, damping = (np.broadcast_to(np.asarray(value, dtype=dtype), edge_shape)
                                for value in (rest_length, stiffness, damping))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv, 1))
    external = np.broadcast_to(np.asarray(external_force, dtype=dtype), position.shape)
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (inv_mass, rest, stiffness, damping, dt)):
        raise ValueError('expected finite nonnegative inverse mass, rest length, coefficients and dt')

    start, end = edges.T
    support = fixed | moving | (inv_mass == 0)
    weight = np.where(support, 0, inv_mass)
    impulse = (dt * weight)[..., None]
    drift = np.where(support & ~moving, 0, dt)[..., None]
    free_velocity = velocity + impulse * external
    displacement = drift * free_velocity
    free_delta = position[:, end] - position[:, start] + (displacement[:, end] - displacement[:, start])
    relative = free_velocity[:, end] - free_velocity[:, start]
    incidence = np.zeros((len(edges), nnode), dtype=dtype)
    rows = np.arange(len(edges))
    incidence[rows, start] -= 1
    incidence[rows, end] += 1
    mobility = (incidence * weight[:, None, :]) @ incidence.T
    scale = np.where(dt == 0, 1, np.sqrt(damping + dt * stiffness))
    trial = position
    for _ in range(iterations):
        length, tangent = _normalize(trial[:, end] - trial[:, start])
        active = (length > 0) & (~tension_only | (length >= rest))
        extension = np.sum(tangent * free_delta, axis=-1) - rest
        rate = np.sum(tangent * relative, axis=-1)
        load = stiffness * extension + damping * rate
        scaled = tangent * scale[..., None]
        matrix = dt[..., None] * mobility * (scaled @ scaled.swapaxes(1, 2))
        rhs = np.divide(load, scale, out=np.zeros_like(load), where=scale > 0)
        tension = _response(matrix, rhs, scale, active, tension_only)
        force = tangent * tension[..., None]
        node_force = external + cable_nodal_force.run(edges, force, -force, active, nnode).node_force
        updated = np.where(impulse == 0, velocity, velocity + impulse * node_force)
        trial = np.where(drift == 0, position, position + drift * updated)
    reaction = np.where(support[..., None], -node_force, 0)
    return CableAxialImplicit(tension, node_force, reaction, trial, updated)
