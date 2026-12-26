"""Axial dry friction for maximal-coordinate TGS joints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class JointLossTrace(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    axis: np.ndarray
    response: np.ndarray
    speed: np.ndarray
    delta: np.ndarray
    impulse: np.ndarray
    loss: np.ndarray
    budget: np.ndarray
    spent: np.ndarray
    dissipation: np.ndarray


def _rows(xpos, xquat, first, second, local_axis, local_anchor, hinge):
    rotation = _math.quat_to_mat(xquat)
    axis = np.einsum('...ij,...j->...i', rotation[first], local_axis)
    arm = np.einsum('...ij,...j->...i', rotation[second], local_anchor)
    lever = np.stack((xpos[second] - xpos[first] + arm, arm), axis=2)
    direction = np.stack((-axis, axis), axis=2)
    spin = np.where(hinge, direction, np.cross(lever, direction))
    return axis, np.concatenate((np.where(hinge, 0, direction), spin), axis=-1)


def tgs_joint_loss(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, local_axis, hinge,
                   frictionloss, valid, timestep, substeps, iterations=1, local_anchor=None, *,
                   accumulated=None) -> JointLossTrace:
    """Sweep slots in order, immediately updating both ends of each row.

    Body fields start with (env, body): COM positions, unit wxyz poses, world
    velocities, scalar inverse masses and constant world inverse inertias.
    Zero inverse weights prescribe motion. Each (env, slot) has two body ids,
    a nonzero axis local to end 0, boolean hinge (else slide) and valid bits.
    Positive speed is end 1 relative to end 0. A slide measures the axial
    coordinate of end 1's local_anchor (default COM) in end 0's rotating
    frame. A constant local offset on end 0 drops out of its derivative.

    Body histories are post-integration. Slot axis and response are sampled
    at substep entry; speed (pre-update) and delta have an extra sweep axis.
    impulse and loss are net impulse and dissipated work per substep. Whole
    step budget, spent and dissipation are per slot. frictionloss is a force
    or torque bound; unused substep allowance does not carry forward.

    accumulated (env, slot), default zero, is the impulse of each row in the first substep that the
    velocities already contain (earlier sweeps of the same substep): the first substep's accumulator
    starts from it, so the bound applies to it plus this call's changes, and its impulse includes it.
    """
    dtype = xpos.dtype
    if local_anchor is None:
        local_anchor = np.zeros_like(local_axis)
    fields = (xquat, linear, angular, inv_mass, inv_inertia, local_axis, local_anchor)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer counts')
    duration = np.asarray(timestep, dtype=dtype)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive timestep')
    if valid.dtype != np.bool_ or hinge.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError('expected boolean masks and integer body ids')
    ids = body[valid]
    if np.any((ids < 0) | (ids >= xpos.shape[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body ids')
    unit, length = _math.normalize_with_norm(np.where(valid[..., None], local_axis, 0))
    force = np.where(valid, np.asarray(frictionloss, dtype=dtype), 0)
    if np.any(valid & (~np.isfinite(length) | (length < 1e-15))) or np.any(~np.isfinite(force) | (force < 0)):
        raise ValueError('expected nonzero axes and finite nonnegative frictionloss')
    unit = np.where(valid[..., None], unit, 0)
    anchor = np.where(valid[..., None], local_anchor, 0)
    pair = np.where(valid[..., None], body, 0)
    env = np.arange(len(xpos))[:, None]
    first, second = (env, pair[..., 0]), (env, pair[..., 1])
    mass = inv_mass[env[..., None], pair]
    inertia = inv_inertia[env[..., None], pair]
    velocity = np.concatenate((linear, angular), axis=-1)
    step = duration / dtype.type(substeps)
    limit = force * step
    history = []
    for index in range(substeps):
        axis, jac = _rows(xpos, xquat, first, second, unit, anchor, hinge[..., None, None])
        spin = np.einsum('...ij,...j->...i', inertia, jac[..., 3:])
        update = np.concatenate((mass[..., None] * jac[..., :3], spin), axis=-1)
        response = np.sum(jac * update, axis=(-2, -1))
        impulse = np.zeros_like(response)
        if accumulated is not None and not index:
            impulse[...] = np.where(valid, np.asarray(accumulated, dtype=dtype), 0)
        loss = np.zeros_like(response)
        speed = np.empty((*valid.shape, iterations), dtype)
        delta = np.empty_like(speed)
        for sweep in range(iterations):
            for slot in range(valid.shape[1]):
                ends = (env, pair[:, slot])
                rate = np.sum(jac[:, slot] * velocity[ends], axis=(-2, -1))
                weight = response[:, slot]
                correction = np.divide(rate, weight, out=np.zeros_like(rate), where=weight > 0)
                bound = limit[:, slot]
                total = np.clip(impulse[:, slot] - correction, -bound, bound)
                change = total - impulse[:, slot]
                velocity[ends] += update[:, slot] * change[:, None, None]
                loss[:, slot] -= change * (rate + 0.5 * weight * change)
                impulse[:, slot] = total
                speed[:, slot, sweep] = rate
                delta[:, slot, sweep] = change
        linear, angular = np.split(velocity, 2, axis=-1)
        xpos = xpos + step * linear
        direction, norm = _math.normalize_with_norm(angular)
        rotation = _math.axis_angle_to_quat(direction, norm * step)
        rotated = _math.normalize(_math.quat_mul(rotation, xquat))
        xquat = np.where(norm[..., None] > 0, rotated, xquat)
        history.append((xpos, xquat, linear.copy(), angular.copy(), axis, response, speed, delta, impulse, loss))
    traces = [np.stack(values, axis=2) for values in zip(*history, strict=True)]
    impulses, losses = traces[-2:]
    spent = np.sum(np.abs(impulses), axis=2)
    return JointLossTrace(*traces, force * duration, spent, np.sum(losses, axis=2))
