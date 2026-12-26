"""Frame-local noslip requests, island wake and post-solve correction."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.sleep.island_sleep_update.reference import _components
from neuron_sim.solver.noslip.noslip_sweep.reference import noslip_sweep


class NoslipSleepResult(NamedTuple):
    request: np.ndarray
    wake: np.ndarray
    active: np.ndarray
    asleep: np.ndarray
    quiet_time: np.ndarray
    participating: np.ndarray
    delta_impulse: np.ndarray
    tangent_impulse: np.ndarray
    qvel: np.ndarray


def _requests(rows, columns, velocity, bias, loaded, threshold):
    slip = np.einsum('ecij,ej->eci', rows, velocity) + bias
    block = rows @ columns
    determinant = block[..., 0, 0] * block[..., 1, 1] - block[..., 1, 0] ** 2
    _, failed = _chol.factor(block.reshape(-1, 2, 2))
    usable = loaded & (determinant > 0) & ~failed.reshape(loaded.shape)
    return usable & (np.hypot(slip[..., 0], slip[..., 1]) > threshold[:, None])


def run(body_island, dynamic, asleep, quiet_time, qvel, body_id, valid, normal_impulse, friction,
        jacobian, response, tangent_impulse, external_slip, iterations, slip_threshold=0):
    """Correct existing contacts without advancing the sleep clock or integrating poses.

    Body fields (E,B) use current island labels (-1 unassigned). qvel (E,B,D)
    includes applied warm starts on awake bodies. Sleepers start at rest;
    fixed support motion must be supplied through additive external_slip.
    Each valid (E,C) slot links body_id (...,2); the two tangent rows of
    jacobian (...,2,B*D) and response (...,B*D,2) use body-major order.
    tangent_impulse and external_slip both have shape (E,C,2).

    A usable positive disk requests correction for entry slip strictly above
    the scalar or per-environment wake threshold. All valid dynamic links
    relay requests, not mere solver participation. wake marks transitions.
    Scan only fully active contacts, including initially resting ones. Keep
    frozen velocities and skipped valid caches intact; invalid slots clear.
    """
    nenv, nbody, width = qvel.shape
    bodies = (nenv, nbody)
    slots = valid.shape
    nv = nbody * width
    if any(field.shape != bodies for field in (body_island, dynamic, asleep, quiet_time)):
        raise ValueError('inconsistent body shapes')
    if (valid.ndim != 2 or slots[0] != nenv or body_id.shape != (*slots, 2)
            or normal_impulse.shape != slots or friction.shape != slots
            or jacobian.shape != (*slots, 2, nv) or response.shape != (*slots, nv, 2)
            or tangent_impulse.shape != (*slots, 2) or external_slip.shape != (*slots, 2)):
        raise ValueError('inconsistent contact shapes')
    if any(mask.dtype != bool for mask in (dynamic, asleep, valid)):
        raise ValueError('expected boolean masks')
    if body_island.dtype.kind != 'i' or body_id.dtype.kind not in 'iu':
        raise ValueError('expected integer labels and endpoints')
    fields = (quiet_time, normal_impulse, friction, jacobian, response, tangent_impulse, external_slip)
    if qvel.dtype not in (np.float32, np.float64) or any(field.dtype != qvel.dtype for field in fields):
        raise ValueError('expected matching float32 or float64 fields')
    threshold = np.broadcast_to(np.asarray(slip_threshold, dtype=qvel.dtype), (nenv,))
    if np.any(~np.isfinite(threshold) | (threshold < 0)):
        raise ValueError('expected finite nonnegative slip thresholds')

    connected, bad = _components(body_island, dynamic, body_id, valid)
    if bad.any():
        raise ValueError('valid endpoint out of range')
    endpoints = np.zeros((*slots, nbody), dtype=bool)
    env, slot = np.nonzero(valid)
    endpoints[env[:, None], slot[:, None], body_id[env, slot]] = True
    endpoints &= dynamic[:, None, :]
    component = endpoints @ connected
    allowed = np.repeat(component, width, axis=-1)
    rows = np.where(allowed[:, :, None, :], jacobian, 0)
    columns = np.where(allowed[..., None], response, 0)
    velocity = np.where((dynamic & ~asleep)[..., None], qvel, 0).reshape(nenv, nv)

    slip_bias = np.where(valid[..., None], external_slip, 0)
    loaded = valid & (iterations > 0) & (normal_impulse > 0) & (friction > 0)
    request = _requests(rows, columns, velocity, slip_bias, loaded, threshold)
    excited = (component & request[..., None]).any(axis=1)
    wake = excited & asleep
    active = dynamic & (~asleep | wake)
    scan = endpoints.any(axis=-1) & ~(endpoints & ~active[:, None, :]).any(axis=-1)
    columns = np.where(np.repeat(active, width, axis=1)[:, None, :, None], columns, 0)
    velocity = np.concatenate((velocity, np.ones((nenv, 1), dtype=qvel.dtype)), axis=-1)
    rows = np.concatenate((rows, slip_bias[..., None]), axis=-1)
    columns = np.pad(columns, ((0, 0), (0, 0), (0, 1), (0, 0)))
    delta, impulse, corrected, participating = noslip_sweep(
        velocity, normal_impulse, rows, columns, friction, tangent_impulse, scan, iterations
    )
    impulse = np.where((valid & ~scan)[..., None], tangent_impulse, impulse)
    result = np.where(active[..., None], corrected[:, :-1].reshape(qvel.shape), qvel)
    return NoslipSleepResult(request, wake, active, asleep & ~wake, np.where(excited, 0, quiet_time),
                             participating, delta, impulse, result)
