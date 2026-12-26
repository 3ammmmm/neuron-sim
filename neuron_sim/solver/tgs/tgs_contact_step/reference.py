"""Fixed-budget TGS contact sweeps over shared maximal-coordinate bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.reference import tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_apply_tangent.reference import tgs_apply_tangent
from neuron_sim.solver.tgs.tgs_friction_update.reference import tgs_friction_update
from neuron_sim.solver.tgs.tgs_normal_impulse.reference import tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity
from neuron_sim.solver.tgs.tgs_tangent_response.reference import tgs_tangent_response


class ContactTrace(NamedTuple):
    arm: np.ndarray
    gap: np.ndarray
    bounce: np.ndarray
    target: np.ndarray
    impulse: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


def _sweep(index, linear, angular, mass, inertia, arm, frame, effective, response, target,
           friction, valid, impulse):
    velocity, spin = linear[index], angular[index]
    normal, tangent = frame[:, 0], frame[:, 1:]
    speed = tgs_normal_velocity(velocity, spin, arm, normal, valid)
    impulse[:, 0], change = tgs_normal_impulse(speed, target, effective, impulse[:, 0], valid)
    velocity, spin = tgs_apply_normal_impulse(velocity, spin, mass, inertia, arm, normal, change, valid)
    point = velocity + np.cross(spin, arm)
    slip = np.einsum('eij,ej->ei', tangent, point[:, 1] - point[:, 0])
    impulse[:, 1:], delta, _ = tgs_friction_update(slip, response, impulse[:, 1:], impulse[:, 0], friction, valid)
    linear[index], angular[index], _ = tgs_apply_tangent(velocity, spin, mass, inertia, arm, tangent, delta, valid)


def tgs_contact_step(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0,
                     friction, restitution, threshold, valid, timestep, substeps, iterations) -> ContactTrace:
    """Advance one step, sweeping contacts in slot order within each environment.

    Body arrays start with (env, body): COM xyz, unit wxyz, world velocities,
    scalar inverse mass and constant world inverse inertia. Zero inverse mass
    and inertia prescribe motion. Each (env, slot) has two distinct body ids,
    two local COM anchors, a fixed orthonormal world row frame (normal from
    0 to 1, two tangents), initial signed gap and a boolean validity flag.
    Friction, restitution and nonnegative speed threshold broadcast to slots.

    Contact histories (env, slot, substep, ...) record entry arms and gaps,
    one-shot restitution speed, full lower speed bound and net frame impulse
    applied to side 1 this substep. A slot's first predicted closing impact
    decides restitution before any sweep. Body histories (env, body, substep,
    component) are post-integration; [:, :, -1] gives the final state.
    """
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer substep and iteration counts')
    dtype = xpos.dtype
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    fields = (xquat, linear, angular, inv_mass, inv_inertia, anchor, frame, gap0)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError('expected boolean validity and integer body ids')
    ids = body[valid]
    if np.any((ids < 0) | (ids >= xpos.shape[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body ids')

    friction, restitution, threshold = (
        np.broadcast_to(np.asarray(value, dtype=dtype), valid.shape) for value in (friction, restitution, threshold)
    )
    env = np.arange(len(xpos))[:, None, None]
    pair = np.where(valid[..., None], body, 0)
    mass, inertia = inv_mass[env, pair], inv_inertia[env, pair]
    anchor = np.where(valid[..., None, None], anchor, 0)
    frame = np.where(valid[..., None, None], frame, 0)
    normal = frame[..., 0, :]
    displacement = np.zeros_like(xpos)
    linear, angular = linear.copy(), angular.copy()
    closed = np.zeros_like(valid)
    history = []
    for step in range(substeps):
        arm = np.einsum('...ij,...j->...i', _math.quat_to_mat(xquat)[env, pair], anchor)
        if step == 0:
            initial = arm
        motion = displacement[env, pair] + (arm - initial)
        relative = motion[:, :, 1] - motion[:, :, 0]
        gap = np.where(valid, gap0 + np.sum(normal * relative, axis=-1), 0)
        _, effective = tgs_normal_mass(arm, np.zeros_like(arm), mass, inertia, normal, valid)
        response, _ = tgs_tangent_response(mass, inertia, arm, frame[..., 1:, :], valid)
        incoming = tgs_normal_velocity(linear[env, pair], angular[env, pair], arm, normal, valid)
        first = ~closed & (effective > 0) & (incoming < 0) & (gap + duration * incoming <= 0)
        closed |= first
        bounce = np.zeros_like(gap)
        hit = first & (incoming < -threshold) & (restitution > 0)
        np.multiply(-incoming, restitution, out=bounce, where=hit)
        bound = -gap / duration
        target = np.where(hit, np.maximum(bound, bounce), bound)
        impulse = np.zeros_like(normal)
        for _ in range(iterations):
            for slot in range(valid.shape[1]):
                _sweep((env[:, 0], pair[:, slot]), linear, angular, mass[:, slot], inertia[:, slot],
                       arm[:, slot], frame[:, slot], effective[:, slot], response[:, slot], target[:, slot],
                       friction[:, slot], valid[:, slot], impulse[:, slot])
        displacement += duration * linear
        axis, speed = _math.normalize_with_norm(angular)
        rotation = _math.axis_angle_to_quat(axis, speed * duration)
        rotated = _math.normalize(_math.quat_mul(rotation, xquat))
        xquat = np.where(speed[..., None] > 0, rotated, xquat)
        history.append((arm, gap, bounce, target, impulse, xpos + displacement, xquat, linear.copy(), angular.copy()))
    return ContactTrace(*(np.stack(values, axis=2) for values in zip(*history, strict=True)))
