"""Fixed-budget TGS contact and joint sweeps on a shared body table."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.tgs_contact_step.reference import _sweep
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity
from neuron_sim.solver.tgs.tgs_tangent_response.reference import tgs_tangent_response


class ContactJointTrace(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    arm: np.ndarray
    gap: np.ndarray
    normal_response: np.ndarray
    tangent_response: np.ndarray
    contact_target: np.ndarray
    contact_active: np.ndarray
    contact_impulse: np.ndarray
    contact_residual: np.ndarray
    joint_anchor: np.ndarray
    axis: np.ndarray
    error: np.ndarray
    joint_response: np.ndarray
    joint_active: np.ndarray
    joint_impulse: np.ndarray
    joint_residual: np.ndarray


def _pairs(body, valid, count):
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu' or body.shape != (*valid.shape, 2):
        raise ValueError('expected boolean masks and integer body pairs')
    ids = body[valid]
    if np.any((ids < 0) | (ids >= count)) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range bodies')
    return np.where(valid[..., None], body, 0)


def _rotate(matrix, vector):
    return np.einsum('...ij,...j->...i', matrix, vector)


def tgs_contact_joint(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0,
                      friction, valid, joint_body, local_anchor, local_axis, target, side, joint_valid,
                      timestep, substeps, iterations, beta=1, max_impulse=np.inf, restitution=0, threshold=0, *,
                      tangential=None, seed=None, inserts=()):
    """Sweep all joints, then each contact (normal before friction), in slot order.

    Body fields (env, body, ...) use COM xyz, wxyz and world velocities and
    inverse inertia. Zero inverse weights prescribe motion. Contact and joint
    tables (env, slot, ...) independently index two bodies per row. Anchors
    are COM-local. Contact frame rows are fixed world normal (0 to 1) and
    tangents; gap0 includes the initial separation. Restitution follows
    tgs_contact_step. Joint axis rotates with side 0; side 0/+1/-1 selects
    equality/lower/upper. The signed impulse cap applies per substep.

    Histories insert time after body or slot. Geometry and joint activation
    are sampled at entry. Impulses are substep totals on side 1, contact
    active means positive normal load. Residuals use final velocities with
    entry rows: frame speed minus (contact_target,0,0), and joint speed
    minus bias for active rows. Poses are post-integration.

    The keyword hooks default to the computation above. ``seed(linear, angular, arm)`` runs at the
    entry of the first substep, adds its impulses to the velocities in place and returns them (frame
    components, env, slot, 3) as the start of that substep's accumulators. ``tangential(linear,
    angular, xquat, arm, contacts, mass, inertia, frame, response, impulse, friction, valid,
    duration)`` replaces the friction update of the sweeps: the sweeps solve the normals only and the
    hook runs once per substep after them, updating the velocities and ``impulse[..., 1:]`` in place.
    ``inserts`` is a sequence of ``(place, hook)``: each ``hook(linear, angular, position, xquat, impulse,
    duration)`` updates the velocities in place, in the order given, once per substep at the substep's
    entry after the seed (place ``'entry'``) or after the sweeps and the tangential hook (place
    ``'exit'``), or in every sweep after the joint rows and before the contacts (place ``'sweep'``,
    called with the further argument ``sweep``, the sweep's index within the substep); position and
    xquat are the substep's entry poses, impulse its contact accumulators.
    """
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer counts')
    if any(place not in ('entry', 'sweep', 'exit') for place, _ in inserts):
        raise ValueError("expected insert places 'entry', 'sweep' or 'exit'")
    dtype = xpos.dtype
    fields = (xquat, linear, angular, inv_mass, inv_inertia, anchor, frame, gap0, local_anchor, local_axis)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    contacts = _pairs(body, valid, xpos.shape[1])
    joints = _pairs(joint_body, joint_valid, xpos.shape[1])
    side = np.asarray(side)
    target, beta, cap = (np.asarray(value, dtype=dtype) for value in (target, beta, max_impulse))
    if np.any(joint_valid & (~np.isin(side, (-1, 0, 1)) | ~(cap >= 0))):
        raise ValueError('expected joint side 0, +1 or -1 and nonnegative cap')
    lower = np.where(side == 1, 0, -cap)
    upper = np.where(side == -1, 0, cap)
    lower, upper = (np.broadcast_to(value, joint_valid.shape) for value in (lower, upper))
    friction, restitution, threshold = (
        np.broadcast_to(np.asarray(value, dtype=dtype), valid.shape) for value in (friction, restitution, threshold)
    )
    env = np.arange(len(xpos))[:, None, None]
    mass, inertia = inv_mass[env, contacts], inv_inertia[env, contacts]
    anchor = np.where(valid[..., None, None], anchor, 0)
    frame = np.where(valid[..., None, None], frame, 0)
    normal = frame[..., 0, :]
    local_anchor = np.where(joint_valid[..., None, None], local_anchor, 0)
    local_axis = np.where(joint_valid[..., None], local_axis, 0)
    velocity = np.concatenate((linear, angular), axis=-1)
    linear, angular = velocity[..., :3], velocity[..., 3:]
    displacement = np.zeros_like(xpos)
    position = xpos
    closed = np.zeros_like(valid)
    history = []
    for step in range(substeps):
        matrix = _math.quat_to_mat(xquat)
        arm = _rotate(matrix[env, contacts], anchor)
        if step == 0:
            initial = arm
            start = None if seed is None else seed(linear, angular, arm)
        motion = displacement[env, contacts] + (arm - initial)
        gap = np.where(valid, gap0 + np.sum(normal * (motion[:, :, 1] - motion[:, :, 0]), axis=-1), 0)
        response, effective = tgs_normal_mass(arm, np.zeros_like(arm), mass, inertia, normal, valid)
        tangent, _ = tgs_tangent_response(mass, inertia, arm, frame[..., 1:, :], valid)
        incoming = tgs_normal_velocity(linear[env, contacts], angular[env, contacts], arm, normal, valid)
        first = ~closed & (response > 0) & (incoming < 0) & (gap + duration * incoming <= 0)
        closed |= first
        hit = first & (incoming < -threshold) & (restitution > 0)
        bound = -gap / duration
        goal = np.where(hit, np.maximum(bound, -incoming * restitution), bound)

        basis = matrix[env, joints]
        offset = _rotate(basis, local_anchor)
        points = np.where(joint_valid[..., None, None], position[env, joints] + offset, 0)
        axis = _rotate(basis[:, :, 0], local_axis)
        separation = points[:, :, 1] - points[:, :, 0]
        error = np.where(joint_valid, np.sum(axis * separation, axis=-1) - target, 0)
        active = joint_valid & ((side == 0) | (side * error <= 0))
        bias = np.where(active, -beta * error / duration, 0)
        direction = np.stack((-axis, axis), axis=2)
        offset[:, :, 0] += separation
        torque = np.cross(offset, direction)
        jac = np.concatenate((direction, torque), axis=-1)
        push = np.concatenate((inv_mass[env, joints, None] * direction,
                               _rotate(inv_inertia[env, joints], torque)), axis=-1)
        weight = np.sum(jac * push, axis=(-2, -1))
        solve = active & (weight > 0)
        signed = np.zeros_like(weight)
        impulse = np.zeros_like(normal) if step or start is None else start.copy()
        sliding = friction if tangential is None else np.zeros_like(friction)
        for place, insert in inserts:
            if place == 'entry':
                insert(linear, angular, position, xquat, impulse, duration)
        for sweep in range(iterations):
            for slot in range(joints.shape[1]):
                index = (env[:, 0], joints[:, slot])
                speed = np.sum(jac[:, slot] * velocity[index], axis=(1, 2))
                change = np.divide(bias[:, slot] - speed, weight[:, slot], out=np.zeros_like(speed),
                                   where=solve[:, slot])
                old = signed[:, slot]
                new = np.where(solve[:, slot], np.clip(old + change, lower[:, slot], upper[:, slot]), 0)
                velocity[index] += push[:, slot] * (new - old)[:, None, None]
                signed[:, slot] = new
            for place, insert in inserts:
                if place == 'sweep':
                    insert(linear, angular, position, xquat, impulse, duration, sweep)
            for slot in range(contacts.shape[1]):
                _sweep((env[:, 0], contacts[:, slot]), linear, angular, mass[:, slot], inertia[:, slot],
                       arm[:, slot], frame[:, slot], effective[:, slot], tangent[:, slot], goal[:, slot],
                       sliding[:, slot], valid[:, slot], impulse[:, slot])
        if tangential is not None:
            tangential(linear, angular, xquat, arm, contacts, mass, inertia, frame, tangent, impulse, friction,
                       valid, duration)
        for place, insert in inserts:
            if place == 'exit':
                insert(linear, angular, position, xquat, impulse, duration)

        point_speed = linear[env, contacts] + np.cross(angular[env, contacts], arm)
        residual = _rotate(frame, point_speed[:, :, 1] - point_speed[:, :, 0])
        residual[..., 0] -= goal
        joint_residual = np.where(active, np.sum(jac * velocity[env, joints], axis=(-2, -1)) - bias, 0)
        displacement += duration * linear
        position = xpos + displacement
        direction, rate = _math.normalize_with_norm(angular)
        turn = _math.axis_angle_to_quat(direction, rate * duration)
        xquat = np.where(rate[..., None] > 0, _math.normalize(_math.quat_mul(turn, xquat)), xquat)
        history.append((position, xquat, linear.copy(), angular.copy(), arm, gap, response, tangent, goal,
                        impulse[..., 0] > 0, impulse, residual, points, axis, error, weight, active, signed,
                        joint_residual))
    return ContactJointTrace(*(np.stack(field, axis=2) for field in zip(*history, strict=True)))
