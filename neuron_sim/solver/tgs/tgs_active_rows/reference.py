"""Fixed-order unilateral TGS sweeps with reversible current-substep impulses."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity


class ActiveRowsTrace(NamedTuple):
    gap: np.ndarray
    predicted_gap: np.ndarray
    active: np.ndarray
    impulse: np.ndarray
    delta_impulse: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


def tgs_active_rows(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0,
                    valid, timestep, substeps, iterations, old_impulse=0, delta_linear=None, delta_angular=None):
    """Solve supplied normal rows without refreshing the contact set.

    Body arrays start with (env, body): COM xyz, unit wxyz, world velocities,
    inverse mass and fixed world inverse inertia. Optional world velocity
    increments (env, body, substep, xyz) precede each solve. Each (env, slot)
    has two distinct ids, two COM-local anchors, fixed world unit normal
    from 0 to 1, initial signed separation and validity. Input velocities
    already include the first substep's nonnegative trial old_impulse.

    At each visit predict separation without this row's trial response, but
    with all other updates so far. A responding row participates iff that
    prediction is nonpositive. Only the change in impulse updates velocities.
    Once integrated, impulses are committed and the next solve starts at zero.

    Row histories (env, slot, substep) give entry gap, last visit prediction
    and activity, final total and net change since entry. Body histories
    (env, body, substep, component) are post-integration.
    """
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer substep and iteration counts')
    dtype = xpos.dtype
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    fields = (xquat, linear, angular, inv_mass, inv_inertia, anchor, normal, gap0, delta_linear, delta_angular)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields if field is not None):
        raise ValueError('expected matching float32 or float64 arrays')
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError('expected boolean validity and integer body ids')
    ids = body[valid]
    if np.any((ids < 0) | (ids >= xpos.shape[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body ids')

    env = np.arange(len(xpos))[:, None, None]
    pair = np.where(valid[..., None], body, 0)
    mass, inertia = inv_mass[env, pair], inv_inertia[env, pair]
    anchor = np.where(valid[..., None, None], anchor, 0)
    normal = np.where(valid[..., None], normal, 0)
    old = np.where(valid, np.asarray(old_impulse, dtype=dtype), 0)
    if np.any(old < 0) or not np.all(np.isfinite(old)):
        raise ValueError('expected finite nonnegative old impulses')
    displacement = np.zeros_like(xpos)
    linear, angular = linear.copy(), angular.copy()
    history = []
    for step in range(substeps):
        if delta_linear is not None:
            linear += delta_linear[:, :, step]
        if delta_angular is not None:
            angular += delta_angular[:, :, step]
        arm = np.einsum('...ij,...j->...i', _math.quat_to_mat(xquat)[env, pair], anchor)
        if step == 0:
            initial = arm
        motion = displacement[env, pair] + (arm - initial)
        gap = np.where(valid, gap0, 0) + np.sum(normal * (motion[:, :, 1] - motion[:, :, 0]), axis=-1)
        response, effective = tgs_normal_mass(arm, np.zeros_like(arm), mass, inertia, normal, valid)
        start = np.where(response > 0, old, 0) if step == 0 else np.zeros_like(gap)
        impulse = start.copy()
        predicted = np.empty_like(gap)
        active = np.empty_like(valid)
        for _ in range(iterations):
            for slot in range(valid.shape[1]):
                row = np.s_[:, slot]
                index = env[:, 0], pair[row]
                velocity, spin = linear[index], angular[index]
                speed = tgs_normal_velocity(velocity, spin, arm[row], normal[row], valid[row])
                free = speed - response[row] * impulse[row]
                predicted[row] = gap[row] + duration * free
                active[row] = (response[row] > 0) & (predicted[row] <= 0)
                total = np.where(active[row], -predicted[row] / duration * effective[row], 0)
                change = total - impulse[row]
                linear[index], angular[index] = tgs_apply_normal_impulse(
                    velocity, spin, mass[row], inertia[row], arm[row], normal[row], change, valid[row]
                )
                impulse[row] = total
        displacement += duration * linear
        axis, speed = _math.normalize_with_norm(angular)
        rotation = _math.axis_angle_to_quat(axis, speed * duration)
        rotated = _math.normalize(_math.quat_mul(rotation, xquat))
        xquat = np.where(speed[..., None] > 0, rotated, xquat)
        history.append((gap, predicted, active, impulse, impulse - start, xpos + displacement, xquat,
                        linear.copy(), angular.copy()))
    return ActiveRowsTrace(*(np.stack(values, axis=2) for values in zip(*history, strict=True)))
