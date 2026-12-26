"""Frame impulse cache and first-substep TGS velocity initialization."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


class FrameHistory(NamedTuple):
    contact_id: np.ndarray
    body: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray
    timestep: np.ndarray


class WarmStart(NamedTuple):
    source: np.ndarray
    impulse: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


def _duration(timestep, dtype):
    duration = np.array(timestep, dtype=dtype)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive frame timestep')
    return duration


def _live(contact_id, body, anchor, valid, enabled):
    if contact_id.dtype.kind not in 'iu' or body.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise ValueError('expected integer identities and boolean validity')
    live = valid & (contact_id >= 0) & np.asarray(enabled, dtype=bool)
    for slot in range(1, live.shape[1]):
        same = live[:, :slot] & (contact_id[:, :slot] == contact_id[:, slot, None])
        same &= (body[:, :slot] == body[:, slot, None]).all(axis=-1)
        same &= (anchor[:, :slot] == anchor[:, slot, None]).all(axis=(-2, -1))
        live[:, slot] &= ~same.any(axis=1)
    return live


def save_frame_history(contact_id, body, anchor, valid, frame, impulse, timestep, enabled=True) -> FrameHistory:
    """Replace the whole cache after solving, using net impulses for the full frame.

    Include the seed exactly once in the supplied totals. Negative IDs, invalid
    or disabled contacts and repeated identical keys leave no record. Keep
    distinct local anchor pairs of a manifold even when they share an ID.
    """
    live = _live(contact_id, body, anchor, valid, enabled)
    return FrameHistory(
        np.where(live, contact_id, 0), np.where(live[..., None], body, 0),
        np.where(live[..., None, None], anchor, 0), live, np.where(live[..., None, None], frame, 0),
        np.where(live[..., None], impulse, 0), _duration(timestep, frame.dtype),
    )


def _claim(source, live, contact_id, body, anchor, history, tolerance):
    available = history.valid.copy()
    for slot in range(live.shape[1]):
        match = available & live[:, slot, None] & (history.contact_id == contact_id[:, slot, None])
        match &= (history.body == body[:, slot, None]).all(axis=-1)
        env, old = np.nonzero(match)
        delta = history.anchor[env, old] - anchor[env, slot]
        squared = np.sum(delta * delta, axis=-1)
        near = (squared <= tolerance * tolerance).all(axis=-1)
        cost = np.full(match.shape, np.inf, dtype=anchor.dtype)
        cost[env[near], old[near]] = squared[near].sum(axis=-1)
        rows = np.flatnonzero(np.isfinite(cost).any(axis=1))
        chosen = cost[rows].argmin(axis=1)
        source[rows, slot] = chosen
        available[rows, chosen] = False


def tgs_frame_warmstart(contact_id, body, anchor, valid, frame, friction, arm, linear, angular, inv_mass,
                        inv_inertia, timestep, substep, history=None, enabled=True, anchor_tol=0) -> WarmStart:
    """Call at each zero-based substep entry with the previous frame's snapshot.

    Per (env, slot): integer ID, ordered distinct body indices (2,), local
    COM anchors and current world arms (2,3), boolean validity, orthonormal
    world rows (normal 0->1, two tangents). Friction and enabled broadcast
    to slots. Body fields start with (env, body) and use world coordinates.
    Floating arrays share float32 or float64 precision.

    In current slot order choose the unused same-key old slot minimizing
    summed squared anchor drift, ties by old slot. Each end must be within
    anchor_tol. Scale by full frame durations, not substep lengths. Returned
    impulses are already in the velocities; solve with increments only.
    """
    dtype = frame.dtype
    duration = _duration(timestep, dtype)
    tolerance = np.asarray(anchor_tol, dtype=dtype)
    if tolerance.ndim or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('expected a finite nonnegative anchor tolerance')
    if not isinstance(substep, (int, np.integer)) or substep < 0:
        raise ValueError('expected a nonnegative substep index')
    source = np.full(valid.shape, -1, dtype=np.intp)
    impulse = np.zeros((*valid.shape, 3), dtype=dtype)
    linear, angular = linear.copy(), angular.copy()
    if substep != 0 or history is None or not history.valid.shape[1]:
        return WarmStart(source, impulse, linear, angular)

    live = _live(contact_id, body, anchor, valid, enabled)
    if np.any((body[live] < 0) | (body[live] >= linear.shape[1])) or np.any(body[live, 0] == body[live, 1]):
        raise ValueError('expected distinct in-range body indices')
    _claim(source, live, contact_id, body, anchor, history, tolerance)
    matched = source >= 0
    env, slot = np.nonzero(matched)
    old = (env, source[env, slot])
    world = np.einsum('ni,nij->nj', history.impulse[old], history.frame[old])
    world *= duration / history.timestep
    impulse[matched] = np.einsum('nij,nj->ni', frame[matched], world)
    normal = impulse[..., 0]
    np.maximum(normal, 0, out=normal)
    coefficient = np.where(matched, np.asarray(friction, dtype=dtype), 0)
    impulse[..., 1:] = friction_disk_projection(normal, coefficient, impulse[..., 1:], matched)

    active = matched & (normal > 0)
    world = np.einsum('ni,nij->nj', impulse[active], frame[active])
    pair = np.stack((-world, world), axis=1)
    index = (np.repeat(np.nonzero(active)[0], 2), body[active].ravel())
    torque = np.cross(arm[active], pair).reshape(-1, 3)
    delta = inv_mass[index][:, None] * pair.reshape(-1, 3)
    spin = np.einsum('nij,nj->ni', inv_inertia[index], torque)
    for velocity, change in ((linear, delta), (angular, spin)):
        moving = np.any(change != 0, axis=-1)
        np.add.at(velocity, (index[0][moving], index[1][moving]), change[moving])
    return WarmStart(source, impulse, linear, angular)
