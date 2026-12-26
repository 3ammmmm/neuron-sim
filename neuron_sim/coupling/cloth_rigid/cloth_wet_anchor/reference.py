"""Wet membrane prediction followed by two-way moving attachments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_node_step.reference import ClothNodeStep, cloth_node_step
from neuron_sim.cloth.loads.cloth_attachment.reference import ClothAttachment, cloth_attachment
from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import ClothHygrostrain, cloth_hygrostrain
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math


class ClothWetAnchor(NamedTuple):
    wet: ClothHygrostrain
    predicted: ClothNodeStep
    target_position: np.ndarray
    target_velocity: np.ndarray
    attachment: ClothAttachment
    cloth: ClothNodeStep
    rigid: maximal_free_motion.FreeMotionResult


def cloth_wet_anchor(
    reference, faces, moisture, alpha_warp, alpha_weft, warp, weft, shear,
    position, velocity, mass, xpos, xquat, body_velocity, omega, body_mass, inertia,
    bindings, weights, local_offset, stiffness, damping, dt, enabled=True, active=True,
    fixed=False, body_fixed=False, external_force=0.0, body_force=0.0, body_torque=0.0,
) -> ClothWetAnchor:
    """Rebuild wet metrics from dry UV and absolute (env, face) moisture.

    Predict nodes with membrane and external loads only. Each active row
    (node0, node1, node2, body) samples predicted position and velocity with
    barycentric weights. Its target uses the input COM and wxyz pose, with
    local_offset measured from that COM. Inactive rows may contain padding.
    Commit both sides once from the original state with the resulting loads;
    feed only cloth and rigid motion back, never predicted states or forces.
    """
    wet = cloth_hygrostrain(reference, position, faces, moisture, alpha_warp, alpha_weft,
                           warp, weft, shear, fixed, enabled)
    dtype = position.dtype
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))

    def advance(force):
        return cloth_node_step(
            np.empty((0, 3), int), np.empty((len(position), 0, 3, 3), dtype),
            np.empty((0, 4), int), np.empty((len(position), 0, 4, 3), dtype),
            force, mass, position, velocity, fixed, position, step[:, None],
        )

    predicted = advance(wet.node_force + np.asarray(external_force, dtype=dtype))
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    if (xpos.ndim != 3 or len(xpos) != len(position) or xquat.shape != (*xpos.shape[:2], 4)
            or omega.shape != xpos.shape):
        raise ValueError('inconsistent body states')
    active = np.broadcast_to(active, (len(position), len(bindings)))
    if active.dtype != np.bool_:
        raise TypeError('expected a boolean active mask')
    env, row = np.nonzero(active)
    body = bindings[row, 3]
    if np.any(body < 0) or np.any(body >= xpos.shape[1]):
        raise IndexError('active body index out of range')
    arm = np.zeros((*active.shape, 3), dtype=dtype)
    local = np.broadcast_to(np.asarray(local_offset, dtype=dtype), arm.shape)[active]
    arm[active] = (_math.quat_to_mat(xquat[env, body]) @ local[..., None])[..., 0]
    loads = cloth_attachment(predicted.position, predicted.velocity, bindings, weights, xpos, body_velocity,
                             stiffness, damping, active, offset=arm, angular_velocity=omega)
    target_position = np.zeros_like(arm)
    target_velocity = np.zeros_like(arm)
    target_position[active] = xpos[env, body] + arm[active]
    target_velocity[active] = body_velocity[env, body] + np.cross(omega[env, body], arm[active])
    cloth = advance(predicted.total_force + loads.node_force)
    rigid = maximal_free_motion.run(
        xpos, xquat, body_velocity, omega, body_mass, inertia,
        loads.anchor_force + np.asarray(body_force, dtype=dtype),
        loads.anchor_torque + np.asarray(body_torque, dtype=dtype), 0.0, step, fixed=body_fixed,
    )
    return ClothWetAnchor(wet, predicted, target_position, target_velocity, loads, cloth, rigid)


def run(*inputs):
    """Flat tensor interface in BINDING order."""
    result = cloth_wet_anchor(*inputs)
    return (*result.wet, *result.predicted, result.target_position, result.target_velocity,
            *result.attachment, *result.cloth, *result.rigid)
