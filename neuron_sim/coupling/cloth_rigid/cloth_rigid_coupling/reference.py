"""Two-way cloth attachments to maximal-coordinate bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_node_step.reference import ClothNodeStep, cloth_node_step
from neuron_sim.cloth.loads.cloth_attachment.reference import ClothAttachment, cloth_attachment
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.primitives.vector_math import reference as _math


class ClothRigidCoupling(NamedTuple):
    target_position: np.ndarray
    target_velocity: np.ndarray
    attachment: ClothAttachment
    cloth: ClothNodeStep
    rigid: maximal_free_motion.FreeMotionResult


def cloth_rigid_coupling(
    position, velocity, mass, xpos, xquat, body_velocity, omega, body_mass, inertia,
    bindings, weights, local_offset, stiffness, damping, dt, *, active=True,
    fixed=False, body_fixed=False, external_force=0.0, body_force=0.0, body_torque=0.0,
) -> ClothRigidCoupling:
    """Evaluate both loads at step start, then advance both states once.

    Each binding is (node0, node1, node2, body). Local COM offsets broadcast
    to (env, binding, 3); unit wxyz xquat rotates them into world space.
    Disabled rows have zero targets. Attachment anchor loads are per body,
    including fixed supports, with moments about the current COM. Additional
    world loads are preassembled per node or body, excluding attachments.
    Fixed nodes retain position and stop. Pass the returned cloth and rigid
    states back for the next step; dt is scalar or per environment.
    """
    dtype = position.dtype
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    if xpos.shape[:1] != position.shape[:1] or xquat.shape != xpos.shape[:2] + (4,) or omega.shape != xpos.shape:
        raise ValueError('expected matching body states and environment count')
    shape = (len(position), len(bindings))
    active = np.broadcast_to(active, shape)
    env, row = np.nonzero(active)
    body = bindings[row, 3]
    if np.any(body < 0) or np.any(body >= xpos.shape[1]):
        raise IndexError('active body index out of range')
    arm = np.zeros((*shape, 3), dtype=dtype)
    local = np.broadcast_to(np.asarray(local_offset, dtype=dtype), arm.shape)[env, row]
    rotation = _math.quat_to_mat(xquat)[env, body]
    arm[env, row] = (rotation @ local[..., None])[..., 0]
    loads = cloth_attachment(
        position, velocity, bindings, weights, xpos, body_velocity, stiffness, damping,
        active, offset=arm, angular_velocity=omega,
    )
    target_position = np.zeros_like(arm)
    target_velocity = np.zeros_like(arm)
    target_position[env, row] = xpos[env, body] + arm[env, row]
    target_velocity[env, row] = body_velocity[env, body] + np.cross(omega[env, body], arm[env, row])

    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))
    cloth = cloth_node_step(
        np.empty((0, 3), int), np.empty((len(position), 0, 3, 3), dtype),
        np.empty((0, 4), int), np.empty((len(position), 0, 4, 3), dtype),
        loads.node_force + np.asarray(external_force, dtype=dtype), mass, position, velocity,
        fixed, position, step[:, None],
    )
    rigid = maximal_free_motion.run(
        xpos, xquat, body_velocity, omega, body_mass, inertia,
        loads.anchor_force + np.asarray(body_force, dtype=dtype),
        loads.anchor_torque + np.asarray(body_torque, dtype=dtype), 0.0, step, fixed=body_fixed,
    )
    return ClothRigidCoupling(target_position, target_velocity, loads, cloth, rigid)
