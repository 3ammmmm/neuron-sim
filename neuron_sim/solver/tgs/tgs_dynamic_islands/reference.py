"""Batched normal TGS with substep-local dynamic components."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_impulse.reference import tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity


class DynamicIslandTrace(NamedTuple):
    body_island: np.ndarray
    row_island: np.ndarray
    arm: np.ndarray
    gap: np.ndarray
    normal_velocity: np.ndarray
    impulse: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


def _islands(mobile, pair, valid):
    labels = np.where(mobile, np.arange(mobile.shape[1], dtype=np.int32), -1)
    env = np.arange(len(labels))[:, None]
    for slot in range(valid.shape[1]):
        left, right = labels[env, pair[:, slot]].T
        merge = valid[:, slot] & (left >= 0) & (right >= 0)
        replace = merge[:, None] & (labels == np.maximum(left, right)[:, None])
        labels = np.where(replace, np.minimum(left, right)[:, None], labels)
    owners = labels[env[:, :, None], pair].max(axis=-1)
    return labels, np.where(valid, owners, -1)


def tgs_dynamic_islands(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0,
                        valid, timestep, iterations) -> DynamicIslandTrace:
    """Advance one timestep with valid[environment, row, substep].

    Each row has constant body ids (2,), local COM anchors (2,3), world unit
    normal from first to second and initial signed gap. Body velocities and
    inverse inertia are world-space; poses use wxyz. Fixed supports have zero
    inverse mass, inverse inertia and velocities. They never connect islands.

    Labels are minimum dynamic body ids; fixed bodies and unused rows get -1.
    Each sweep groups rows by label, preserving slot order within each island.
    Axis 2 records entry geometry and normal speed, net substep impulse, and
    exit body states. Impulses start fresh; prior velocity changes persist.
    """
    dtype = xpos.dtype
    fields = (xquat, linear, angular, inv_mass, inv_inertia, anchor, normal, gap0)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    if valid.ndim != 3 or valid.dtype != np.bool_ or not valid.shape[2]:
        raise ValueError('expected boolean validity with a nonempty substep axis')
    if body.shape != (*valid.shape[:2], 2) or body.dtype.kind not in 'iu' or len(body) != len(xpos):
        raise ValueError('expected integer endpoint pairs per environment and row')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(valid.shape[2])
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    used = valid.any(axis=2)
    ids = body[used]
    if np.any((ids < 0) | (ids >= xpos.shape[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body ids')

    mobile = (inv_mass != 0) | np.any(inv_inertia != 0, axis=(-2, -1))
    env = np.arange(len(xpos))
    pair = np.where(used[..., None], body, 0)
    ends = env[:, None, None], pair
    mass, inertia = inv_mass[ends], inv_inertia[ends]
    anchor = np.where(used[..., None, None], anchor, 0)
    normal = np.where(used[..., None], normal, 0)
    displacement = np.zeros_like(xpos)
    linear, angular = linear.copy(), angular.copy()
    history = []
    for step in range(valid.shape[2]):
        labels, owners = _islands(mobile, pair, valid[:, :, step])
        active = owners >= 0
        order = np.argsort(owners, axis=1, kind='stable')
        arm = np.einsum('...ij,...j->...i', _math.quat_to_mat(xquat)[ends], anchor)
        if step == 0:
            initial = arm
        motion = displacement[ends] + (arm - initial)
        gap = np.where(active, gap0 + np.sum(normal * (motion[:, :, 1] - motion[:, :, 0]), axis=-1), 0)
        arm = np.where(active[..., None, None], arm, 0)
        incoming = tgs_normal_velocity(linear[ends], angular[ends], arm, normal, active)
        _, effective = tgs_normal_mass(arm, np.zeros_like(arm), mass, inertia, normal, active)
        target = -gap / duration
        impulse = np.zeros_like(gap)
        for _ in range(iterations):
            for slot in order.T:
                row = env, slot
                index = env[:, None], pair[row]
                velocity, spin = linear[index], angular[index]
                speed = tgs_normal_velocity(velocity, spin, arm[row], normal[row], active[row])
                impulse[row], delta = tgs_normal_impulse(speed, target[row], effective[row], impulse[row], active[row])
                linear[index], angular[index] = tgs_apply_normal_impulse(
                    velocity, spin, mass[row], inertia[row], arm[row], normal[row], delta, active[row]
                )
        displacement += duration * np.where(mobile[..., None], linear, 0)
        axis, speed = _math.normalize_with_norm(angular)
        rotation = _math.axis_angle_to_quat(axis, speed * duration)
        rotated = _math.normalize(_math.quat_mul(rotation, xquat))
        xquat = np.where((mobile & (speed > 0))[..., None], rotated, xquat)
        history.append((labels, owners, arm, gap, incoming, impulse, xpos + displacement, xquat,
                        linear.copy(), angular.copy()))
    return DynamicIslandTrace(*(np.stack(values, axis=2) for values in zip(*history, strict=True)))
