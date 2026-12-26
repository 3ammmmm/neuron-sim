"""Maximal-coordinate state commit after the island sleep decision."""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.primitives.vector_math import reference as _math


class SleepState(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    qvel: np.ndarray
    qacc_warmstart: np.ndarray
    sleeping: np.ndarray


def _masks(sleeping, wake, active, fixed, flags):
    if sleeping.ndim != 2 or any(mask.shape != sleeping.shape or mask.dtype != np.bool_
                                for mask in (sleeping, wake, active, fixed)):
        raise ValueError('expected boolean (nenv, nbody) masks')
    if flags.shape != sleeping.shape[:1] or flags.dtype.kind not in 'iu':
        raise ValueError('expected integer (nenv,) flags')
    valid = (flags & (1 << bit('BAD_STATE'))) == 0
    dynamic = valid[:, None] & ~fixed
    moving = dynamic & (active | wake)
    continuing = moving & ~sleeping & ~wake
    return dynamic, moving, continuing


def solver_seed(state, wake, active, fixed, flags):
    """Before solving, expose old acceleration only for uninterrupted activity."""
    _, _, continuing = _masks(state.sleeping, wake, active, fixed, flags)
    return np.where(continuing[..., None], state.qacc_warmstart, 0)


def run(state: SleepState, qacc, xfrc_applied, inv_mass, inv_inertia, dt, *, wake, active, fixed, flags) -> SleepState:
    """Commit one semi-implicit step without inferring wake events from forces.

    All arrays start with (nenv, nbody) except integer flags and scalar dt.
    COM positions (3), unit wxyz orientations (4), linear/angular velocities
    and accelerations (6), force/COM torque (6) and inverse inertia (3,3)
    use world axes. qacc excludes the supplied one-frame external wrench.
    Inputs are not modified; resubmitting a wrench applies it again.

    sleeping describes the previous commit. Either active (including peers
    selected upstream) or an explicit wake advances once. New sleepers stop;
    waking bodies start at rest. A wake on an already moving body invalidates
    its solver seed but retains its velocity. Only fresh total acceleration
    is saved. Fixed bodies and BAD_STATE environments retain all state.
    """
    dynamic, moving, _ = _masks(state.sleeping, wake, active, fixed, flags)
    dtype = state.xpos.dtype
    fields = ((state.xpos, (3,)), (state.xquat, (4,)), (state.qvel, (6,)),
              (state.qacc_warmstart, (6,)), (qacc, (6,)), (xfrc_applied, (6,)),
              (inv_mass, ()), (inv_inertia, (3, 3)))
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype or field.shape != dynamic.shape + tail for field, tail in fields
    ):
        raise ValueError('expected matching float32 or float64 body arrays')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')

    xpos, xquat, qvel, warmstart, sleeping = (field.copy() for field in state)
    sleeping[dynamic] = ~moving[dynamic]
    qvel[dynamic & (~moving | state.sleeping)] = 0
    warmstart[dynamic & ~moving] = 0
    wrench = xfrc_applied[moving]
    acceleration = qacc[moving]
    acceleration[:, :3] += inv_mass[moving, None] * wrench[:, :3]
    acceleration[:, 3:] += np.einsum('bij,bj->bi', inv_inertia[moving], wrench[:, 3:])
    warmstart[moving] = acceleration
    velocity = qvel[moving] + dt * acceleration
    qvel[moving] = velocity
    xpos[moving] += dt * velocity[:, :3]
    quat = xquat[moving]
    local = _math.rotate(velocity[:, 3:], _math.quat_inv(quat))
    xquat[moving] = _math.quat_integrate(quat, local, dt)
    return SleepState(xpos, xquat, qvel, warmstart, sleeping)
