"""Transfer and replay maximal-coordinate joint impulses between frames."""

from typing import NamedTuple

import numpy as np


class JointFrame(NamedTuple):
    """Per (environment, slot): integer ID, type, body pair, validity and geometry.

    frame holds three orthonormal world axes as rows. active selects the six
    local rows (linear xyz, angular xyz), including any active stops. For a
    local z axis, ball, hinge and slider equality masks are respectively
    111000, 111110 and 110111. Types are stable tags, not row counts.
    """

    joint_id: np.ndarray
    joint_type: np.ndarray
    body_id: np.ndarray
    valid: np.ndarray
    frame: np.ndarray
    active: np.ndarray


class JointHistory(NamedTuple):
    joints: JointFrame
    impulse: np.ndarray


class WarmStart(NamedTuple):
    source: np.ndarray
    velocity: np.ndarray
    history: JointHistory


def _matches(joints, current, slot):
    ends = current.body_id[:, slot, None]
    same = (joints.body_id == ends).all(axis=-1)
    flipped = (joints.body_id == ends[..., ::-1]).all(axis=-1)
    return ((same | flipped) & (joints.joint_id == current.joint_id[:, slot, None])
            & (joints.joint_type == current.joint_type[:, slot, None]))


def _live(joints):
    return joints.valid & (joints.joint_id >= 0) & joints.active.any(axis=-1)


def _snapshot(joints, live):
    for slot in range(1, live.shape[1]):
        repeated = _matches(joints, joints, slot)[:, :slot] & live[:, :slot]
        live[:, slot] &= ~repeated.any(axis=1)
    return JointFrame(np.where(live, joints.joint_id, 0), np.where(live, joints.joint_type, 0),
                      np.where(live[..., None], joints.body_id, 0), live,
                      np.where(live[..., None, None], joints.frame, 0), live[..., None] & joints.active)


def save_history(joints, impulse):
    """Snapshot solved totals (including the seed once), replacing all old slots.

    Keep only the first live occurrence of each ID/type/unordered pair.
    Negative IDs, disabled joints and joints without active rows retire.
    """
    snapshot = _snapshot(joints, _live(joints))
    return JointHistory(snapshot, np.where(snapshot.active, impulse, 0))


def run(history, joints, arm, lower, upper, inv_mass, inv_inertia, velocity) -> WarmStart:
    """Apply a saved history once to unseeded world COM velocities, without mutation.

    arm (env, slot, 2, 3) gives current world offsets from each COM. Local
    impulse on end 1 is bounded by lower/upper broadcastable to (env, slot, 6).
    Body arrays start with (env, body); inverse inertia is world (3, 3),
    velocity is linear then angular (6,). All floats share float32 or float64.
    source is -1 for cold starts. Use returned history directly if no further
    solve occurs, otherwise save_history with the final accumulated impulses.
    """
    if joints.body_id.dtype.kind not in 'iu':
        raise ValueError('expected integer body indices')
    live = _live(joints)
    candidates = np.nonzero(live)
    ends = joints.body_id[candidates]
    if np.any((ends < 0) | (ends >= velocity.shape[1])) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('expected distinct in-range endpoints')
    dynamic = (inv_mass != 0) | inv_inertia.any(axis=(-2, -1))
    live[candidates] = dynamic[candidates[0][:, None], ends].any(axis=1)
    seed = np.zeros(joints.active.shape, dtype=velocity.dtype)
    current = _snapshot(joints, live)
    source = np.full(live.shape, -1, dtype=np.intp)
    old = history.joints
    if old.valid.shape[1]:
        for slot in range(live.shape[1]):
            matches = old.valid & _matches(old, current, slot)
            found = current.valid[:, slot] & matches.any(axis=1)
            source[found, slot] = matches[found].argmax(axis=1)

    env, slot = np.nonzero(source >= 0)
    previous = env, source[env, slot]
    target = env, slot
    ends = current.body_id[target]
    basis = current.frame[target]
    local = np.where(old.active[previous], history.impulse[previous], 0)
    world = local.reshape(-1, 2, 3) @ old.frame[previous]
    world[old.body_id[previous][:, 0] != ends[:, 0]] *= -1
    rotated = (world @ basis.swapaxes(-1, -2)).reshape(-1, 6)
    lo = np.broadcast_to(np.asarray(lower, dtype=seed.dtype), seed.shape)[target]
    hi = np.broadcast_to(np.asarray(upper, dtype=seed.dtype), seed.shape)[target]
    seed[target] = np.where(current.active[target], np.clip(rotated, lo, hi), 0)

    applied = seed[target].reshape(-1, 2, 3) @ basis
    total = np.zeros_like(velocity)
    for end, sign in enumerate((-1, 1)):
        linear = sign * applied[:, 0]
        angular = sign * applied[:, 1] + np.cross(arm[env, slot, end], linear)
        np.add.at(total, (env, ends[:, end]), np.concatenate((linear, angular), axis=1))
    delta = np.empty_like(total)
    delta[..., :3] = inv_mass[..., None] * total[..., :3]
    delta[..., 3:] = np.einsum('ebij,ebj->ebi', inv_inertia, total[..., 3:])
    updated = np.add(velocity, delta, out=velocity.copy(), where=delta != 0)
    return WarmStart(source, updated, JointHistory(current, seed))
