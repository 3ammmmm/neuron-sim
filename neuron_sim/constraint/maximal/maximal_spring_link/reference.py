"""Axial spring-dampers between maximal-coordinate rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion


class SpringLinkResult(NamedTuple):
    anchors: np.ndarray
    point_velocity: np.ndarray
    length: np.ndarray
    speed: np.ndarray
    tension: np.ndarray
    endpoint_force: np.ndarray
    endpoint_torque: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


def run(xpos, xquat, velocity, omega, mass, inertia, body_id, local_anchor, rest_length,
        stiffness, damping, dt, tension_only=False, valid=True, fixed=False) -> SpringLinkResult:
    """Evaluate all links at step entry, then advance once under their summed loads.

    Body inputs follow maximal_free_motion (world COM states, body inertia).
    Static body_id (nlink, 2) uses -1 for a stationary world point, with
    zero COM arm. Anchors broadcast to (nenv, nlink, 2, 3) in local COM
    coordinates or absolute world coordinates for -1. Link parameters and
    boolean masks broadcast to (nenv, nlink). Positive speed means separation;
    positive tension pulls end 0 toward end 1. Unilateral links exert no
    compression or slack damping. Coincident anchors have zero speed and load.
    """
    dtype = xpos.dtype
    nenv, nbody, _ = xpos.shape
    body_id = np.asarray(body_id)
    if body_id.ndim != 2 or body_id.shape[1] != 2 or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected two integer body indices per link')
    if np.any((body_id < -1) | (body_id >= nbody)) or np.any(body_id[:, 0] == body_id[:, 1]):
        raise ValueError('expected distinct bodies or a body and world')
    batch = (nenv, len(body_id))
    local_anchor = np.broadcast_to(np.asarray(local_anchor, dtype=dtype), batch + (2, 3))
    rest, spring, damper = (np.broadcast_to(np.asarray(value, dtype=dtype), batch)
                            for value in (rest_length, stiffness, damping))
    valid = np.broadcast_to(valid, batch)
    tension_only = np.broadcast_to(tension_only, batch)
    if valid.dtype != np.bool_ or tension_only.dtype != np.bool_:
        raise ValueError('expected boolean link masks')
    if not np.all((rest >= 0) & (spring >= 0) & (damper >= 0)):
        raise ValueError('expected nonnegative rest length, stiffness and damping')

    attached = body_id >= 0
    index = np.maximum(body_id, 0)
    mask = attached[..., None]
    arm = np.where(mask, _math.rotate(local_anchor, xquat[:, index]), 0)
    anchors = np.where(mask, xpos[:, index] + arm, local_anchor)
    points = np.where(mask, velocity[:, index] + np.cross(omega[:, index], arm), 0)
    delta = anchors[:, :, 1] - anchors[:, :, 0]
    length = _math.norm(delta)
    axis = np.divide(delta, length[..., None], out=np.zeros_like(delta), where=length[..., None] > 0)
    speed = np.sum(axis * (points[:, :, 1] - points[:, :, 0]), axis=-1)
    tension = spring * (length - rest) + damper * speed
    active = valid & (length > 0) & (~tension_only | ((length >= rest) & (tension > 0)))
    tension = np.where(active, tension, 0)
    pull = tension[..., None] * axis
    pair = np.stack((pull, -pull), axis=2)
    moment = np.cross(arm, pair)

    force = np.zeros_like(xpos)
    torque = np.zeros_like(xpos)
    ids = body_id[attached]
    np.add.at(force, (slice(None), ids), pair[:, attached])
    np.add.at(torque, (slice(None), ids), moment[:, attached])
    state = maximal_free_motion.run(xpos, xquat, velocity, omega, mass, inertia, force, torque, 0, dt, fixed)
    return SpringLinkResult(anchors, points, length, speed, tension, pair, moment, force, torque,
                            state.velocity, state.omega, state.xpos, state.xquat)
