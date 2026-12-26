"""Compliant material points coupled to maximal-coordinate rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RigidAttachment(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    body_velocity: np.ndarray
    omega: np.ndarray
    material_anchor: np.ndarray
    rigid_anchor: np.ndarray
    multiplier: np.ndarray
    response: np.ndarray
    delta_multiplier: np.ndarray
    correction: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    no_response: np.ndarray


def pbd_rigid_attachment(timestep, position, predicted_position, inv_mass, valid,
                         xpos, xquat, predicted_xpos, predicted_xquat, body_inv_mass, inv_inertia,
                         body_valid, bindings, weights, body_id, local_anchor, compliance,
                         constraint_valid, iterations) -> RigidAttachment:
    """Project predicted states in row order. Recover world speeds from step-start poses.

    Shared bindings (C,N) select distinct nodes; body_id (C,) selects the COM.
    Weights (E,C,N) sum to one. Unit wxyz maps local to world; inv_inertia
    (E,B,3,3) is symmetric positive semidefinite in the body frame. Zero
    inverse mass locks translation; zero inverse inertia locks orientation.
    Disabled or padded links leave zero diagnostics and anchors. Zero physical
    response or a singular solve skips the update even for a nonzero error.

    Final anchors and accumulated multiplier are (E,C,3). Fields from response
    onward start with (E,iterations,C): unsoftened inverse effective mass,
    multiplier increment, per-node displacement, COM displacement, world
    rotation vector and skip mask, each evaluated at that row's turn.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if bindings.ndim != 2 or not bindings.shape[1] or body_id.shape != (len(bindings),):
        raise ValueError('expected (C,N) bindings and (C,) body_id')
    nenv, nodes, _ = position.shape
    bodies = (nenv, xpos.shape[1])
    links = (nenv, len(bindings))
    for indices, size in ((bindings, nodes), (body_id, bodies[1])):
        if indices.dtype.kind not in 'iu' or np.any((indices < 0) | (indices >= size)):
            raise ValueError('expected in-range integer indices')
    for mask, shape in ((valid, (nenv, nodes)), (body_valid, bodies), (constraint_valid, links)):
        if mask.dtype != np.bool_ or mask.shape != shape:
            raise ValueError('expected per-environment boolean validity masks')
    for shape, group in (
        ((*valid.shape, 3), (position, predicted_position)), (valid.shape, (inv_mass,)),
        ((*bodies, 3), (xpos, predicted_xpos)), ((*bodies, 4), (xquat, predicted_xquat)),
        (bodies, (body_inv_mass,)), ((*bodies, 3, 3), (inv_inertia,)),
        ((*links, bindings.shape[1]), (weights,)), ((*links, 3), (local_anchor,)), (links, (compliance,)),
    ):
        if any(field.shape != shape for field in group):
            raise ValueError(f'expected shape {shape}')
        if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in group):
            raise TypeError('expected matching float32 or float64 arrays')
    active = constraint_valid & valid[:, bindings].all(axis=-1) & body_valid[:, body_id]
    for mass in (inv_mass[valid], body_inv_mass[body_valid], compliance[active]):
        if not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError('expected finite nonnegative inverse masses and compliance')
    bary = weights[active]
    if (np.any(np.diff(np.sort(bindings[active.any(axis=0)]), axis=1) == 0)
            or not np.isfinite(local_anchor[active]).all() or not np.isfinite(bary).all()
            or np.any((bary < 0) | (bary > 1))
            or np.any(np.abs(bary.sum(axis=-1) - 1) > bindings.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected distinct nodes, finite anchors and normalized barycentric weights')

    moving = body_valid & (body_inv_mass > 0)
    spinning = body_valid & inv_inertia.any(axis=(-2, -1))
    points = np.where(valid[..., None], position, 0)
    dynamic = valid & (inv_mass > 0)
    points[dynamic] = predicted_position[dynamic]
    center, quat = xpos.copy(), xquat.copy()
    center[moving], quat[spinning] = predicted_xpos[moving], predicted_xquat[spinning]
    multiplier = np.zeros_like(local_anchor)
    trace = (nenv, iterations, len(bindings))
    response = np.zeros((*trace, 3, 3), dtype)
    change = np.zeros((*trace, 3), dtype)
    correction = np.zeros((*trace, bindings.shape[1], 3), dtype)
    translation, rotation = np.zeros_like(change), np.zeros_like(change)
    skipped = np.ones(trace, bool)
    identity = np.eye(3, dtype=dtype)
    for sweep in range(iterations):
        for row, indices in enumerate(bindings):
            env = np.flatnonzero(active[:, row])
            if not env.size:
                continue
            body = body_id[row]
            slots = (env[:, None], indices)
            key = (env, sweep, row)
            weight = weights[env, row]
            mobility = weight * inv_mass[slots]
            linear = (weight * mobility).sum(axis=1) + body_inv_mass[env, body]
            frame = _math.quat_to_mat(quat[env, body])
            world = frame @ inv_inertia[env, body] @ frame.swapaxes(1, 2)
            arm = _math.rotate(local_anchor[env, row], quat[env, body])
            skew = np.cross(identity, arm[:, None, :])
            matrix = linear[:, None, None] * identity + skew @ world @ skew.swapaxes(1, 2)
            response[key] = matrix
            alpha = compliance[env, row] / (dt * dt)
            system = matrix + alpha[:, None, None] * identity
            solve = matrix.any(axis=(1, 2)) & ((linear + alpha) > 0)
            lower, failed = _chol.factor(np.where(solve[:, None, None], system, identity))
            solve &= ~failed
            skipped[key] = ~solve
            material = (weight[..., None] * points[slots]).sum(axis=1)
            error = material - (center[env, body] + arm)
            rhs = -error - alpha[:, None] * multiplier[env, row]
            delta = np.zeros_like(rhs)
            delta[solve] = _chol.solve(lower[solve], rhs[solve])
            change[key] = delta
            multiplier[env, row] += delta
            shift = mobility[..., None] * delta[:, None, :]
            move = -body_inv_mass[env, body, None] * delta
            spin = np.einsum('eij,ej->ei', world, np.cross(delta, arm))
            correction[key], translation[key], rotation[key] = shift, move, spin
            rows, ends = np.nonzero((mobility > 0) & solve[:, None])
            points[env[rows], indices[ends]] += shift[rows, ends]
            mobile = solve & moving[env, body]
            center[env[mobile], body] += move[mobile]
            axis, angle = _math.normalize_with_norm(spin)
            turn = angle > 0
            increment = _math.axis_angle_to_quat(axis[turn], angle[turn])
            quat[env[turn], body] = _math.normalize(_math.quat_mul(increment, quat[env[turn], body]))

    material_anchor, rigid_anchor = np.zeros_like(multiplier), np.zeros_like(multiplier)
    env, rows = np.nonzero(active)
    ends = (env, body_id[rows])
    material_anchor[active] = (bary[..., None] * points[env[:, None], bindings[rows]]).sum(axis=1)
    rigid_anchor[active] = center[ends] + _math.rotate(local_anchor[active], quat[ends])
    velocity = pbd_velocity_recovery(dt, position, points, inv_mass, valid)
    body_velocity, omega = np.zeros_like(center), np.zeros_like(center)
    body_velocity[moving] = (center[moving] - xpos[moving]) / dt
    relative = _math.quat_mul(quat[spinning], _math.quat_inv(xquat[spinning]))
    axis, angle = _math.quat_to_axis_angle(np.where(relative[:, :1] < 0, -relative, relative))
    omega[spinning] = axis * (angle / dt)[:, None]
    return RigidAttachment(points, velocity, center, quat, body_velocity, omega, material_anchor,
                           rigid_anchor, multiplier, response, change, correction, translation, rotation, skipped)
