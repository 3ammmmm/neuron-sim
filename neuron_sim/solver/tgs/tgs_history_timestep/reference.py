"""Variable-duration TGS contact sweeps with interval-valued impulse history."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection
from neuron_sim.solver.tgs.tgs_contact_step.reference import _sweep
from neuron_sim.solver.tgs.tgs_frame_warmstart.reference import FrameHistory, _claim, _live
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_tangent_response.reference import tgs_tangent_response


class HistoryTrace(NamedTuple):
    source: np.ndarray
    seed: np.ndarray
    impulse: np.ndarray
    cumulative: np.ndarray
    covered: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    history: FrameHistory


def _restore(contact_id, body, anchor, frame, friction, first, history, anchor_tol):
    source = np.full(first.shape, -1, dtype=np.intp)
    rate = np.zeros_like(frame[..., 0, :])
    if history is None or not history.valid.shape[1]:
        return source, rate
    duration = np.broadcast_to(history.timestep, history.valid.shape)
    usable = history.valid & np.isfinite(duration) & (duration > 0)
    _claim(source, first, contact_id, body, anchor, history._replace(valid=usable), anchor_tol)
    matched = source >= 0
    rows, slots = np.nonzero(matched)
    old = (rows, source[matched])
    world = np.einsum('ni,nij->nj', history.impulse[old], history.frame[old])
    rate[matched] = np.einsum('nij,nj->ni', frame[matched], world) / duration[old][:, None]
    normal = rate[..., 0]
    np.maximum(normal, 0, out=normal)
    rate[..., 1:] = friction_disk_projection(normal, friction, rate[..., 1:], matched)
    return source, rate


def _commit(linear, angular, inv_mass, inv_inertia, body, arm, frame, seed):
    rows, slots = np.nonzero(seed[..., 0] > 0)
    world = np.einsum('ni,nij->nj', seed[rows, slots], frame[rows, slots])
    for side, push in enumerate((-world, world)):
        index = rows, body[rows, slots, side]
        torque = np.cross(arm[rows, slots, side], push)
        np.add.at(linear, index, inv_mass[index][:, None] * push)
        np.add.at(angular, index, np.einsum('nij,nj->ni', inv_inertia[index], torque))


def tgs_history_timestep(xpos, xquat, linear, angular, inv_mass, inv_inertia, force, contact_id, body,
                         anchor, frame, gap0, friction, valid, duration, iterations, history=None,
                         anchor_tol=0) -> HistoryTrace:
    """Solve supplied contact lifetimes, without collision detection or restitution.

    Body arrays (env, body, ...) use world velocities, constant world inverse
    inertia, COM force and wxyz orientation. Each (env, slot) has ordered body
    indices, two COM-local anchors, initial signed gap and fixed world rows
    (normal 0->1, two tangents). duration (env, step) is nonnegative; zero
    rounds are padding. valid (env, slot, step) specifies contact presence.

    Match only at the first positive round. Split the projected old impulse
    by h / old coverage, committing each share once before delta-only sweeps.
    Missing or invalid intervals start cold. Release preserves solved momentum
    and totals but invalidates reuse; re-entry starts a fresh interval. Only
    positive, responsive rounds count. History.timestep is per slot on output;
    scalar FrameHistory durations are also accepted on input. Trace axis 2 is
    the substep, with post-step body state and local-frame impulse on side 1.
    """
    dtype = xpos.dtype
    if duration.ndim != 2 or not duration.shape[1] or not np.all(np.isfinite(duration) & (duration >= 0)):
        raise ValueError('expected finite nonnegative substep durations')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations <= 0:
        raise ValueError('expected a positive iteration count')
    rows, steps = duration.shape
    contacts = contact_id.shape
    bodies = inv_mass.shape
    if (len(contacts) != 2 or len(bodies) != 2 or contacts[0] != rows or bodies[0] != rows
            or body.shape != (*contacts, 2) or valid.shape != (*contacts, steps) or valid.dtype != np.bool_):
        raise ValueError('expected per-environment bodies and contact lifetimes')
    shapes = [((*bodies, 3), (xpos, linear, angular, force)), ((*bodies, 4), (xquat,)),
              ((*bodies, 3, 3), (inv_inertia,)), ((*contacts, 2, 3), (anchor,)),
              ((*contacts, 3, 3), (frame,)), (contacts, (gap0,)), (bodies, (inv_mass,)), (duration.shape, (duration,))]
    if dtype not in (np.float32, np.float64) or any(
        field.shape != shape or field.dtype != dtype for shape, fields in shapes for field in fields
    ):
        raise ValueError('expected matching float32 or float64 fields')
    tolerance = np.asarray(anchor_tol, dtype=dtype)
    if tolerance.ndim or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('expected finite nonnegative anchor tolerance')
    present = valid & (duration[:, None, :] > 0)
    live = _live(contact_id, body, anchor, present.any(axis=2), True)
    ids = body[live]
    if np.any((ids < 0) | (ids >= bodies[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body indices')
    friction = np.where(live, np.asarray(friction, dtype=dtype), 0)
    if not np.all(np.isfinite(friction) & (friction >= 0)):
        raise ValueError('expected finite nonnegative friction')
    first = live & present[np.arange(rows), :, (duration > 0).argmax(axis=1)]
    source, rate = _restore(contact_id, body, anchor, frame, friction, first, history, tolerance)
    env = np.arange(rows)[:, None, None]
    pair = np.where(live[..., None], body, 0)
    index = env, pair
    mass, inertia = inv_mass[index], inv_inertia[index]
    anchor = np.where(live[..., None, None], anchor, 0)
    frame = np.where(live[..., None, None], frame, 0)
    normal = frame[..., 0, :]
    linear, angular = linear.copy(), angular.copy()
    displacement = np.zeros_like(xpos)
    total, covered = np.zeros_like(rate), np.zeros_like(gap0)
    ongoing = np.zeros_like(live)
    trace = []
    for step in range(steps):
        dt = duration[:, step, None]
        moving = dt > 0
        linear += dt[..., None] * inv_mass[..., None] * force
        arm = np.einsum('...ij,...j->...i', _math.quat_to_mat(xquat)[index], anchor)
        if step == 0:
            initial = arm
        motion = displacement[index] + (arm - initial)
        gap = gap0 + np.sum(normal * (motion[:, :, 1] - motion[:, :, 0]), axis=-1)
        _, effective = tgs_normal_mass(arm, np.zeros_like(arm), mass, inertia, normal, live & present[..., step])
        active = effective > 0
        response, _ = tgs_tangent_response(mass, inertia, arm, frame[..., 1:, :], active)
        target = np.divide(-gap, dt, out=np.zeros_like(gap), where=active)
        rate[moving & ~active] = 0
        seed = rate * dt[..., None]
        _commit(linear, angular, inv_mass, inv_inertia, pair, arm, frame, seed)
        impulse = seed.copy()
        for _ in range(iterations):
            for slot in range(contacts[1]):
                _sweep((env[:, 0], pair[:, slot]), linear, angular, mass[:, slot], inertia[:, slot],
                       arm[:, slot], frame[:, slot], effective[:, slot], response[:, slot], target[:, slot],
                       friction[:, slot], active[:, slot], impulse[:, slot])
        restart = active & ~ongoing
        total = np.where(restart[..., None], 0, total) + impulse
        covered = np.where(restart, 0, covered) + np.where(active, dt, 0)
        ongoing = np.where(moving, active, ongoing)
        displacement += dt[..., None] * linear
        axis, speed = _math.normalize_with_norm(angular)
        rotation = _math.axis_angle_to_quat(axis, speed * dt)
        rotated = _math.normalize(_math.quat_mul(rotation, xquat))
        xquat = np.where((moving & (speed > 0))[..., None], rotated, xquat)
        trace.append((seed, impulse, total, covered, xpos + displacement, xquat, linear.copy(), angular.copy()))
    cache = FrameHistory(contact_id.copy(), body.copy(), anchor, ongoing, frame, total, covered)
    return HistoryTrace(source, *(np.stack(field, axis=2) for field in zip(*trace, strict=True)), cache)
