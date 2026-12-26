"""Compliant rotary supports for cable end frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableRotarySupport(NamedTuple):
    active: np.ndarray
    angle: np.ndarray
    spin: np.ndarray
    deflection: np.ndarray
    local_torque: np.ndarray
    torque: np.ndarray
    reaction: np.ndarray
    power: np.ndarray
    node_torque: np.ndarray
    fixed_reaction: np.ndarray


def _angles(relative, old):
    tangent = relative[..., :, 2]
    sine, axis = _normalize(np.cross(np.array([0, 0, 1], relative.dtype), tangent))
    unresolved = sine <= 4 * np.finfo(relative.dtype).eps
    fallback = _math.normalize(old[..., :2])
    axis[..., :2] = np.where(unresolved[..., None], fallback, axis[..., :2])
    swing = np.arctan2(np.where(unresolved, 0, sine), tangent[..., 2])
    director = _math.rotate(relative[..., :, 0], _math.axis_angle_to_quat(axis, -swing))
    twist = np.arctan2(director[..., 1], director[..., 0])
    projected = _math._dot(old[..., :2], axis[..., :2])
    period = 2 * np.pi
    swing += period * np.rint((projected - swing) / period)
    twist += period * np.rint((old[..., 2] - twist) / period)
    angle = axis * swing[..., None]
    angle[..., 2] = twist
    return angle


def run(material, node_id, omega, support, support_omega, stiffness, damping,
        lower=0, upper=0, enabled=True, fixed=False, previous: CableRotarySupport | None = None) -> CableRotarySupport:
    """Evaluate loads without integrating the prescribed frames or velocities.

    Material is (E,S,3,3), with orthonormal world columns director, binormal,
    tangent. Support frames broadcast to the same shape. Static node_id (S,)
    indexes world omega (E,N,3); support_omega is world (E,S,3). Fixed (E,N)
    nodes retain their loads and report a balancing fixed_reaction.

    Local axes are two swing components and axial twist (radians); spin is
    relative angular velocity in support axes, not Euler angle derivatives.
    Per-axis parameters broadcast to (E,S,3). Equal bounds lock compliantly,
    distinct bounds give free travel with damping only into a stop. Zero
    stiffness and damping free an axis. Torque and opposite reaction are
    world vectors per slot; power is their combined work rate.

    Pass the previous result in unchanged slot order for nearest-turn history
    (changes below pi). At tangent reversal use the previous bend axis or
    local x. Disabled (E,S) slots and missing frames reset history.
    """
    dtype = material.dtype
    if material.ndim != 4 or material.shape[-2:] != (3, 3) or dtype not in (np.float32, np.float64):
        raise ValueError('expected float material frames (nenv, nslot, 3, 3)')
    if omega.ndim != 3 or omega.shape[::2] != (len(material), 3) or omega.dtype != dtype:
        raise ValueError('expected matching angular velocities (nenv, nnode, 3)')
    slots = material.shape[:2]
    node_id = np.asarray(node_id)
    if (node_id.shape != slots[1:] or node_id.dtype.kind not in 'iu'
            or np.any((node_id < 0) | (node_id >= omega.shape[1]))):
        raise ValueError('expected one valid node index per slot')
    enabled = np.broadcast_to(enabled, slots)
    fixed = np.broadcast_to(fixed, omega.shape[:2])
    if enabled.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    support = np.broadcast_to(np.asarray(support, dtype), material.shape)
    inverse = support.swapaxes(-1, -2)
    relative = inverse @ material
    active = enabled & (_math._dot(np.cross(relative[..., :, 0], relative[..., :, 1]), relative[..., :, 2]) > 0)
    valid = active[..., None]
    old = np.zeros(slots + (3,), dtype)
    if previous is not None:
        if previous.angle.shape != old.shape or previous.angle.dtype != dtype:
            raise ValueError('expected matching history')
        old = np.where(previous.active[..., None], previous.angle, 0)
    angle = np.where(valid, _angles(relative, old), 0)
    delta = np.where(valid, omega[:, node_id] - np.asarray(support_omega, dtype), 0)
    spin = np.where(valid, (inverse @ delta[..., None])[..., 0], 0)

    lower, upper, stiffness, damping = (np.asarray(value, dtype) for value in (lower, upper, stiffness, damping))
    if np.any(lower > upper) or np.any(stiffness < 0) or np.any(damping < 0):
        raise ValueError('expected ordered travel and nonnegative coefficients')
    deflection = np.where(valid, angle - np.clip(angle, lower, upper), 0)
    resist = (lower == upper) | ((angle <= lower) & (spin < 0)) | ((angle >= upper) & (spin > 0))
    local = -stiffness * deflection - damping * np.where(resist, spin, 0)
    torque = np.where(valid, (support @ local[..., None])[..., 0], 0)
    power = _math._dot(torque, delta)
    total = np.zeros_like(omega)
    np.add.at(total, (slice(None), node_id), torque)
    reaction = np.where(fixed[..., None], -total, 0)
    return CableRotarySupport(active, angle, spin, deflection, local, torque, -torque, power, total, reaction)
