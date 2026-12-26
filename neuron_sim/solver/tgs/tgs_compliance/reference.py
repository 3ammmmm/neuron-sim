"""Implicit spring-damper normals for shared maximal-coordinate bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity


class ComplianceTrace(NamedTuple):
    arm: np.ndarray
    gap: np.ndarray
    response: np.ndarray
    bias: np.ndarray
    softness: np.ndarray
    impulse: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


def tgs_compliance(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0,
                   compliance, damping, valid, timestep, substeps, iterations) -> ComplianceTrace:
    """Sweep slots in order, then integrate world velocities once per substep.

    Body arrays start with (env, body): COM, unit wxyz, world velocities,
    inverse mass and constant world inverse inertia. Each (env, slot) gives
    two distinct body ids, local COM arms, fixed unit world normal from 0
    to 1, and initial gap (positive apart). Boolean valid may also have a
    trailing substep axis. Geometry continues moving while a slot is off.

    Compliance c (inverse stiffness) and viscous coefficient d broadcast to
    slots. For substep h the loaded row solves v + bias + softness*p = 0,
    softness = c / (h*(h+c*d)). Bias is gap/(h+c*d) in compression; for
    positive gaps only speed beyond closure is damped (bias = gap/h).
    c=0 is hard. Impulse p starts at zero each substep, not each sweep.

    Slot histories record entry geometry and coefficients and the final
    impulse on side 1. Body histories are post-integration. Both use axis 2
    for time; invalid slot outputs are zero.
    """
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer substep and iteration counts')
    dtype = xpos.dtype
    fields = (xquat, linear, angular, inv_mass, inv_inertia, anchor, normal, gap0)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError('expected boolean validity and integer body ids')
    if valid.shape == gap0.shape:
        valid = np.broadcast_to(valid[..., None], (*gap0.shape, substeps))
    if valid.shape != (*gap0.shape, substeps):
        raise ValueError('expected validity per slot or per slot and substep')
    used = valid.any(axis=2)
    ids = body[used]
    if np.any((ids < 0) | (ids >= xpos.shape[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body ids')
    compliance, damping = (np.where(used, np.asarray(value, dtype=dtype), 0) for value in (compliance, damping))
    for value in (compliance, damping):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative compliance and damping')

    scale = duration + compliance * damping
    softness = compliance / (duration * scale)
    env = np.arange(len(xpos))[:, None, None]
    pair = np.where(used[..., None], body, 0)
    mass, inertia = inv_mass[env, pair], inv_inertia[env, pair]
    anchor = np.where(used[..., None, None], anchor, 0)
    normal = np.where(used[..., None], normal, 0)
    displacement = np.zeros_like(xpos)
    linear, angular = linear.copy(), angular.copy()
    history = []
    for step in range(substeps):
        enabled = valid[..., step]
        arm = np.einsum('...ij,...j->...i', _math.quat_to_mat(xquat)[env, pair], anchor)
        if step == 0:
            initial = arm
        motion = displacement[env, pair] + (arm - initial)
        change = np.sum(normal * (motion[:, :, 1] - motion[:, :, 0]), axis=-1)
        gap = np.where(enabled, gap0 + change, 0)
        bias = gap / np.where(gap > 0, duration, scale)
        response, _ = tgs_normal_mass(arm, np.zeros_like(arm), mass, inertia, normal, enabled)
        impulse = np.zeros_like(gap)
        for _ in range(iterations):
            for slot in range(gap.shape[1]):
                index = env[:, 0], pair[:, slot]
                velocity, spin = linear[index], angular[index]
                active = response[:, slot] > 0
                lever, direction = arm[:, slot], normal[:, slot]
                speed = tgs_normal_velocity(velocity, spin, lever, direction, active)
                previous = impulse[:, slot]
                residual = speed + bias[:, slot] + softness[:, slot] * previous
                diagonal = response[:, slot] + softness[:, slot]
                correction = np.divide(residual, diagonal, out=np.zeros_like(speed), where=active)
                updated = np.maximum(previous - correction, 0)
                linear[index], angular[index] = tgs_apply_normal_impulse(
                    velocity, spin, mass[:, slot], inertia[:, slot], lever, direction, updated - previous, active)
                impulse[:, slot] = updated

        displacement += duration * linear
        axis, speed = _math.normalize_with_norm(angular)
        rotation = _math.axis_angle_to_quat(axis, speed * duration)
        rotated = _math.normalize(_math.quat_mul(rotation, xquat))
        xquat = np.where(speed[..., None] > 0, rotated, xquat)
        history.append((np.where(enabled[..., None, None], arm, 0), gap, response, bias,
                        np.where(enabled, softness, 0), impulse, xpos + displacement, xquat,
                        linear.copy(), angular.copy()))
    return ComplianceTrace(*(np.stack(values, axis=2) for values in zip(*history, strict=True)))
