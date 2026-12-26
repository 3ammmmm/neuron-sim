"""Coupled velocity projection for rigid, tetrahedral and cable anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class JointResult(NamedTuple):
    valid: np.ndarray
    no_response: np.ndarray
    failed: np.ndarray
    anchors: np.ndarray
    anchor_velocity: np.ndarray
    fem_response: np.ndarray
    body_response: np.ndarray
    impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    fem_impulse: np.ndarray
    cable_impulse: np.ndarray
    body_reaction: np.ndarray
    angular_reaction: np.ndarray
    fem_reaction: np.ndarray
    cable_reaction: np.ndarray
    body_velocity: np.ndarray
    omega: np.ndarray
    fem_velocity: np.ndarray
    cable_velocity: np.ndarray


def _solve(matrix, rhs, enabled):
    size = matrix.shape[-1]
    identity = np.eye(size, dtype=matrix.dtype)
    matrix = np.where(enabled[:, :, None] & enabled[:, None, :], matrix, identity)
    lower, failed = _chol.factor(matrix)
    pivots = lower.diagonal(axis1=1, axis2=2) ** 2
    cutoff = 3 * np.finfo(matrix.dtype).eps * matrix.diagonal(axis1=1, axis2=2)
    failed |= (~np.isfinite(pivots) | (pivots <= cutoff)).any(axis=1)
    safe = np.where(failed[:, None, None], identity, lower)
    return _chol.solve(safe, np.where(enabled & ~failed[:, None], rhs, 0)), failed


def run(xpos, xquat, body_velocity, omega, body_inv_mass, inv_inertia, body_id, local_anchor,
        fem_position, fem_velocity, fem_inv_mass, tets, owner, weights, cable_position, cable_velocity,
        cable_inv_mass, cable_node, dt, compliance=0, beta=0, active=True, tet_valid=True) -> JointResult:
    """Project velocities without integrating poses. World vectors, unit wxyz orientations.

    State vectors are (env, object, 3); zero inverse mass fixes an object,
    retaining prescribed motion. inv_inertia is world-space (env, body, 3, 3).
    Per-link topology uses owner and weights, COM-local anchor and one
    cable node. dt broadcasts to (env,), tet_valid to (env, tet), other
    controls to (env, link). valid describes embedding independently of active.

    Anchor and point impulse order is body, FEM, cable. Each non-body end
    solves v_end' - v_body' + beta * gap / dt + compliance * p / dt² = 0.
    no_response marks the two omitted rows per link (including fixed pairs).
    Singular systems commit nothing in the affected environment. Reactions
    are support impulses, opposite to the accumulated joint impulses.
    """
    dtype = xpos.dtype
    nenv, nbody, width = xpos.shape
    count = len(owner)
    shape = (nenv, count)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (
        xquat, body_velocity, omega, inv_inertia, local_anchor, weights, fem_position, fem_velocity,
        cable_position, cable_velocity,
    )):
        raise TypeError('expected matching float32 or float64 states and weights')
    if (width != 3 or xquat.shape != (nenv, nbody, 4) or omega.shape != xpos.shape
            or inv_inertia.shape != (nenv, nbody, 3, 3) or local_anchor.shape != (count, 3)):
        raise ValueError('invalid body or local anchor shape')

    def mobility(position, velocity, mass):
        if position.ndim != 3 or position.shape[::2] != (nenv, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching (env, object, 3) states')
        mass = np.broadcast_to(np.asarray(mass, dtype=dtype), position.shape[:2])
        if not np.all(np.isfinite(mass) & (mass >= 0)):
            raise ValueError('invalid inverse mass')
        return mass

    body_mass = mobility(xpos, body_velocity, body_inv_mass)
    fem_mass = mobility(fem_position, fem_velocity, fem_inv_mass)
    cable_mass = mobility(cable_position, cable_velocity, cable_inv_mass)
    if (tets.ndim != 2 or tets.shape[1] != 4 or weights.shape != (count, 4)
            or any(field.shape != (count,) for field in (owner, body_id, cable_node))
            or any(field.dtype.kind not in 'iu' for field in (tets, owner, body_id, cable_node))):
        raise ValueError('invalid joint topology')
    for ids, size in ((body_id, nbody), (tets, fem_position.shape[1]), (cable_node, cable_position.shape[1])):
        if np.any(ids < 0) or np.any(ids >= size):
            raise IndexError('joint index out of bounds')
    active = np.broadcast_to(active, shape)
    tet_valid = np.broadcast_to(tet_valid, (nenv, len(tets)))
    if active.dtype != np.bool_ or tet_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))[:, None]
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), shape)
    compliance = np.broadcast_to(np.asarray(compliance, dtype=dtype), shape)
    if (not np.all(np.isfinite(dt) & (dt > 0)) or not np.all(np.isfinite(beta) & (beta >= 0))
            or not np.all(np.isfinite(compliance) & (compliance >= 0))):
        raise ValueError('expected positive dt and nonnegative finite controls')

    bound = (owner >= 0) & (owner < len(tets))
    nodes = tets[owner[bound]]
    local = weights[bound]
    if (np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0) or not np.all(np.isfinite(local))
            or np.any((local < 0) | (local > 1)) or np.any(abs(local.sum(axis=1) - 1) > 4 * np.finfo(dtype).eps)):
        raise ValueError('expected four distinct nodes and normalized barycentric weights')
    valid = np.zeros(shape, bool)
    valid[:, bound] = tet_valid[:, owner[bound]]
    basis = np.zeros((count, fem_position.shape[1]), dtype=dtype)
    basis[np.flatnonzero(bound)[:, None], nodes] = local
    basis = basis[None] * valid[..., None]
    arm = _math.rotate(local_anchor[None], xquat[:, body_id])
    anchors = np.stack((xpos[:, body_id] + arm, basis @ fem_position, cable_position[:, cable_node]), axis=2)
    speed = body_velocity[:, body_id] + np.cross(omega[:, body_id], arm)
    speeds = np.stack((speed, basis @ fem_velocity, cable_velocity[:, cable_node]), axis=2)

    eye = np.eye(3, dtype=dtype)
    inertia = np.where((body_mass > 0)[..., None, None], inv_inertia, 0)
    skew = np.cross(eye, arm[..., None, :])
    angular = (skew @ inertia[:, body_id])[:, :, None] @ skew.swapaxes(-1, -2)[:, None]
    rigid = angular + body_mass[:, body_id, None, None, None] * eye
    rigid *= (body_id[:, None] == body_id)[..., None, None]
    fem = (basis * fem_mass[:, None]) @ basis.swapaxes(1, 2)
    cable = cable_mass[:, cable_node, None] * (cable_node[:, None] == cable_node)
    blocks = np.tile(rigid, (1, 2, 2, 1, 1))
    blocks[:, :count, :count] += fem[..., None, None] * eye
    blocks[:, count:, count:] += cable[..., None, None] * eye
    size = 6 * count
    matrix = blocks.transpose(0, 1, 3, 2, 4).reshape(nenv, size, size)
    index = np.arange(size)
    enabled = np.tile(active & valid, (1, 2)).repeat(3, axis=1) & (matrix[:, index, index] > 0)
    matrix[:, index, index] += np.tile(compliance / dt**2, (1, 2)).repeat(3, axis=1)
    gap = anchors[:, :, :1] - anchors[:, :, 1:]
    target = speeds[:, :, :1] - speeds[:, :, 1:] + (beta / dt)[..., None, None] * gap
    rhs = target.transpose(0, 2, 1, 3).reshape(nenv, size)
    solution, failed = _solve(matrix, rhs, enabled)
    ends = solution.reshape(nenv, 2, count, 3).swapaxes(1, 2)
    point = -ends.sum(axis=2)
    impulse = np.concatenate((point[:, :, None], ends), axis=2)

    def scatter(state, ids, value):
        total = np.zeros_like(state)
        np.add.at(total, (np.arange(nenv)[:, None], ids), value)
        return total

    body = scatter(xpos, body_id, point)
    torque = scatter(xpos, body_id, np.cross(arm, point))
    nodal = basis.swapaxes(1, 2) @ ends[:, :, 0]
    endpoint = scatter(cable_position, cable_node, ends[:, :, 1])
    link = np.arange(count)
    omitted = ~enabled.reshape(nenv, 2, count, 3).any(axis=3).swapaxes(1, 2) | failed[:, None, None]
    return JointResult(
        valid, omitted, failed, anchors, speeds, fem[:, link, link], rigid[:, link, link], impulse,
        body, torque, nodal, endpoint, np.where(body_mass[..., None] == 0, -body, 0),
        np.where(body_mass[..., None] == 0, -torque, 0), np.where(fem_mass[..., None] == 0, -nodal, 0),
        np.where(cable_mass[..., None] == 0, -endpoint, 0), body_velocity + body_mass[..., None] * body,
        omega + (inertia @ torque[..., None])[..., 0], fem_velocity + fem_mass[..., None] * nodal,
        cable_velocity + cable_mass[..., None] * endpoint,
    )
