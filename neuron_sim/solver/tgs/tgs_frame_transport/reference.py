"""Moving-frame TGS friction for independent pairs of rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.tgs_apply_tangent.reference import tgs_apply_tangent
from neuron_sim.solver.tgs.tgs_stick.reference import StickHistory, tgs_stick
from neuron_sim.solver.tgs.tgs_tangent_response.reference import tgs_tangent_response


class FrameHistory(NamedTuple):
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray
    offset: np.ndarray


class FrameStep(NamedTuple):
    arm: np.ndarray
    carried: np.ndarray
    old_impulse: np.ndarray
    old_offset: np.ndarray
    slip: np.ndarray
    delta: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    sliding: np.ndarray
    history: FrameHistory


def _dot(left, right):
    return np.sum(left * right, axis=-1, keepdims=True)


def _frame(normal, live, history, twist):
    axis = np.eye(3, dtype=normal.dtype)[np.argmin(abs(normal), axis=-1)]
    carried = np.zeros_like(live)
    if history is not None:
        bisector = history.frame[..., 0, :] + normal
        length = np.linalg.norm(bisector, axis=-1)
        carried = live & history.valid & (length > 16 * np.finfo(normal.dtype).eps)
        mid = bisector[carried] / length[carried, None]
        first = history.frame[carried, 1]
        axis[carried] = first - 2 * _dot(first, mid) * mid
    first = _math.normalize(axis - normal * _dot(axis, normal))
    angle = np.where(carried, np.asarray(twist, dtype=normal.dtype), 0)[..., None]
    first = first * np.cos(angle) + np.cross(normal, first) * np.sin(angle)
    frame = np.stack((normal, first, np.cross(normal, first)), axis=-2)
    return np.where(live[..., None, None], frame, 0), carried


def tgs_frame_transport(normal, anchor, xquat, linear, angular, inv_mass, inv_inertia,
                        normal_impulse, friction, timestep, valid, history=None, twist=0) -> FrameStep:
    """Advance one substep per (env, stable slot); replace history after each call.

    Supply the current 0-to-1 normal, COM-local anchors (2,3), unit wxyz
    poses (2,4), world velocities (2,3), inverse masses (2,) and world
    inverse inertias (2,3,3). Load and friction are nonnegative. Velocities
    already include the transported accumulator; apply only the world delta
    to side 1 and its opposite to side 0. Slip is incoming relative point
    velocity in the tangent plane, not the derivative of frame coordinates.

    Frame rows follow the shortest normal rotation, then an optional physical
    twist in radians about the new normal. Re-expressing the previous tangent
    rows alone does not rotate world history. Start with the least aligned
    Cartesian axis (xyz tie order). Antipodal normals within 16 eps restart;
    missing contacts, zero normals and non-SPD responses discard history.
    Sliding clears only the world offset, retaining the bounded impulse.
    """
    direction = np.where(valid[..., None], normal, 0)
    length = np.linalg.norm(direction, axis=-1)
    active = valid & (length > 0)
    direction[active] /= length[active, None]
    frame, carried = _frame(direction, active, history, twist)
    tangent = frame[..., 1:, :]
    arm = np.zeros_like(anchor)
    arm[active] = _math.rotate(anchor[active], xquat[active])
    response, mobile = tgs_tangent_response(inv_mass, inv_inertia, arm, tangent, active)
    determinant = response[..., 0, 0] * response[..., 1, 1] - response[..., 0, 1] ** 2
    live = mobile & (response[..., 0, 0] > 0) & (determinant > 0)
    carried &= live
    frame[~live] = 0
    old = np.zeros((*valid.shape, 2), dtype=normal.dtype)
    offset = np.zeros_like(old)
    if history is not None:
        previous = history.frame[carried, 1:]
        old[carried] = np.einsum('nij,nj->ni', previous, history.impulse[carried])
        offset[carried] = np.einsum('nij,nj->ni', previous, history.offset[carried])

    def world(components):
        return np.einsum('...ij,...i->...j', tangent, components)

    velocity = np.zeros_like(normal)
    point = linear[live] + np.cross(angular[live], arm[live])
    velocity[live] = point[:, 1] - point[:, 0]
    slip = velocity - direction * _dot(direction, velocity)
    slots = np.broadcast_to(np.arange(valid.shape[1]), valid.shape)
    cache = StickHistory(slots, carried, tangent, offset)
    step = tgs_stick(slots, live, tangent, velocity, response, old, normal_impulse, friction, timestep, cache)
    linear, angular, _ = tgs_apply_tangent(linear, angular, inv_mass, inv_inertia, arm, tangent, step.delta, live)
    updated = FrameHistory(live, frame, world(step.impulse), world(step.history.offset))
    return FrameStep(arm, carried, world(old), world(offset), slip, world(step.delta),
                     linear, angular, step.sliding, updated)
