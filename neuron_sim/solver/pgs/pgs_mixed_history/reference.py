"""Warm-started velocity PGS for equality, joint and tendon limit, and friction-loss rows."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import ConstraintType


class MixedHistory(NamedTuple):
    efc_type: np.ndarray
    efc_id: np.ndarray
    direction: np.ndarray
    valid: np.ndarray
    impulse: np.ndarray
    timestep: np.ndarray


class MixedStep(NamedTuple):
    source: np.ndarray
    seed_impulse: np.ndarray
    seed_qvel: np.ndarray
    round_impulse: np.ndarray
    round_qvel: np.ndarray
    impulse: np.ndarray
    qvel: np.ndarray
    history: MixedHistory


def _restore(keys, live, timestep, history):
    source = np.full(live.shape, -1, dtype=np.intp)
    seed = np.zeros(live.shape, dtype=timestep.dtype)
    if history is None or not history.valid.shape[1]:
        return source, seed

    available = history.valid.copy()
    for row in range(live.shape[1]):
        matches = available & live[:, row, None]
        for old, current in zip(history[:3], keys, strict=True):
            matches &= old == current[:, row, None]
        source[:, row] = np.where(matches.any(axis=1), matches.argmax(axis=1), -1)
        available &= ~matches
    env, row = np.nonzero(source >= 0)
    seed[env, row] = history.impulse[env, source[env, row]] * (timestep[env] / history.timestep[env])
    return source, seed


def pgs_mixed_history(qvel, inv_mass, efc_J, target_vel, efc_type, efc_id, direction, efc_active,
                      efc_frictionloss, timestep, iterations, history=None):
    """Scan rows in slot order from free qvel (E,V) with PSD inverse mass (E,V,V).

    efc_J (E,R,V) includes the sign of each limit. Other row inputs are (E,R):
    target J v, ConstraintType, object ID, integer component/side, active mask
    and nonnegative friction force cap. Floats share float32 or float64 dtype.
    The first responding occurrence of each (type, ID, direction) in each
    frame can transfer an impulse, scaled by new/old positive timestep (E,)
    to preserve average force. Replace history each frame, even for R=0.

    Equalities are free, joint and tendon limits nonnegative, DOF/tendon friction bounded by
    +/- timestep * frictionloss. Zero iterations commit the projected seed.
    Snapshots of completed sweeps insert the iteration axis immediately after E.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    if np.any(timestep <= 0):
        raise ValueError('timestep must be positive')
    limit = (efc_type == ConstraintType.LIMIT_JOINT) | (efc_type == ConstraintType.LIMIT_TENDON)
    friction = (efc_type == ConstraintType.FRICTION_DOF) | (efc_type == ConstraintType.FRICTION_TENDON)
    if np.any(efc_active & ~(limit | friction | (efc_type == ConstraintType.EQUALITY))):
        raise ValueError('unsupported active row type')

    jac = np.where(efc_active[..., None], efc_J, 0)
    response = np.einsum('eij,erj->eri', inv_mass, jac)
    diagonal = np.einsum('eri,eri->er', jac, response)
    live = efc_active & (diagonal > 0)
    diagonal = np.where(live, diagonal, 1)
    target = np.where(live, target_vel, 0)
    cap = np.where(live & friction, efc_frictionloss, 0) * timestep[:, None]
    lower = np.where(limit, 0, np.where(friction, -cap, -np.inf))
    upper = np.where(friction, cap, np.inf)

    keys = (efc_type, efc_id, direction)
    source, restored = _restore(keys, live, timestep, history)
    seed = np.clip(restored, lower, upper)
    velocity = qvel.copy()
    warm = np.einsum('eri,er->ei', response, seed)
    np.add(velocity, warm, out=velocity, where=warm != 0)
    seed_qvel = velocity.copy()
    impulse = seed.copy()
    nenv, nrow = live.shape
    round_impulse = np.empty((nenv, iterations, nrow), dtype=qvel.dtype)
    round_qvel = np.empty((nenv, iterations, qvel.shape[1]), dtype=qvel.dtype)
    for step in range(iterations):
        for row in range(nrow):
            speed = np.einsum('ei,ei->e', jac[:, row], velocity)
            candidate = impulse[:, row] + (target[:, row] - speed) / diagonal[:, row]
            projected = np.clip(candidate, lower[:, row], upper[:, row])
            updated = np.where(live[:, row], projected, 0)
            delta = response[:, row] * (updated - impulse[:, row])[:, None]
            np.add(velocity, delta, out=velocity, where=delta != 0)
            impulse[:, row] = updated
        round_impulse[:, step] = impulse
        round_qvel[:, step] = velocity

    cache = MixedHistory(*(np.where(live, key, 0) for key in keys), live, impulse.copy(), timestep.copy())
    return MixedStep(source, seed, seed_qvel, round_impulse, round_qvel, impulse, velocity, cache)
