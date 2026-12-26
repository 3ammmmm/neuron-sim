"""Explicit, one-frame warm starts for compliant particle distances."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class FrameHistory(NamedTuple):
    timestep: np.floating
    constraint_id: np.ndarray
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class FrameStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray
    history: FrameHistory


def _bindings(ids, active):
    rows = []
    for keys, enabled in zip(ids, active, strict=True):
        slots = np.flatnonzero(enabled)
        mapping = {int(keys[slot]): slot for slot in slots}
        if len(mapping) != len(slots):
            raise ValueError('duplicate active constraint ID')
        rows.append(mapping)
    return rows


def _claim(history, current, pairs, rest_length, compliance, step, claimed, initial):
    shape = (len(current), len(history.endpoints))
    if (history.endpoints.shape != (shape[1], 2) or history.endpoints.dtype.kind not in 'iu'
            or history.constraint_id.shape != shape or history.constraint_id.dtype.kind not in 'iu'
            or history.valid.shape != shape or history.valid.dtype != np.bool_):
        raise ValueError('incompatible history layout')
    for values in (history.rest_length, history.compliance, history.multiplier):
        if values.shape != shape or values.dtype != compliance.dtype or not np.isfinite(values[history.valid]).all():
            raise ValueError('incompatible history values')
    if np.any(history.rest_length[history.valid] < 0) or np.any(history.compliance[history.valid] < 0):
        raise ValueError('invalid history parameters')
    old_step = np.asarray(history.timestep, dtype=compliance.dtype)
    if old_step.ndim or not np.isfinite(old_step) or old_step <= 0:
        raise ValueError('invalid history timestep')
    scale = (step / old_step) * (step / old_step)
    previous = _bindings(history.constraint_id, history.valid)
    old_pairs = np.sort(history.endpoints, axis=1)
    for env, row in enumerate(current):
        for key, slot in row.items():
            old = previous[env].get(key)
            if old is None or not np.array_equal(pairs[slot], old_pairs[old]):
                continue
            if rest_length[env, slot] != history.rest_length[env, old]:
                continue
            before = history.compliance[env, old]
            after = compliance[env, slot]
            if (before == 0) != (after == 0):
                continue
            claimed[env, slot] = old
            value = history.multiplier[env, old] * scale
            initial[env, slot] = value * (before / after) if after else value


def pbd_frame_history(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                      endpoints, valid, constraint_valid, iterations, constraint_id, *, history=None,
                      warm_start=False) -> FrameStep:
    """Advance one physical step. Pass only the preceding step's history.

    IDs are unique among enabled edges per environment, shared (C,) or
    batched (E,C). A claim requires the same unordered particle indices,
    rest length and rigidity class. Preserve compliance * lambda / dt²
    for soft edges, lambda / dt² for rigid edges. Apply the seed to the
    prediction once before sequential XPBD sweeps. Unclaimed slots are -1.
    Cold steps still export fresh history; zero sweeps export no bindings.
    """
    if not isinstance(warm_start, (bool, np.bool_)):
        raise TypeError('warm_start must be boolean')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    step = np.asarray(timestep, dtype=position.dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    step = step[()]
    prediction = pbd_predict(step, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if constraint_id.dtype.kind not in 'iu' or constraint_id.shape not in ((len(endpoints),), shape):
        raise ValueError('expected shared or batched integer IDs')
    ids = np.broadcast_to(constraint_id, shape)
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected (E,C) boolean constraint mask')
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    for values in (rest_length, compliance):
        if values.shape != shape or values.dtype != position.dtype:
            raise ValueError('expected (E,C) parameters in particle precision')
        if not np.all(np.isfinite(values[active]) & (values[active] >= 0)):
            raise ValueError('expected finite nonnegative active parameters')
    current = _bindings(ids, active)
    claimed = np.full(shape, -1, np.intp)
    initial = np.zeros_like(compliance)
    if iterations and warm_start and history is not None:
        _claim(history, current, np.sort(endpoints, axis=1), rest_length, compliance, step, claimed, initial)

    multiplier = np.zeros_like(initial)
    solved = np.zeros_like(active)
    first_sweep = 0 if np.any(claimed >= 0) else 1
    for sweep in range(first_sweep, int(iterations) + 1):
        for edge, (left, right) in enumerate(endpoints):
            env = np.flatnonzero(claimed[:, edge] >= 0 if sweep == 0 else active[:, edge])
            delta = projected[env, left] - projected[env, right]
            length = np.hypot.reduce(delta, axis=1)
            weight = inv_mass[env, left] + inv_mass[env, right]
            usable = (length > 0) & (weight > 0)
            if sweep == 0:
                rejected = env[~usable]
                claimed[rejected, edge] = -1
                initial[rejected, edge] = 0
                change = initial[env[usable], edge]
            else:
                solved[env, edge] = usable
                rows = env[usable]
                alpha = compliance[rows, edge] / (step * step)
                residual = length[usable] - rest_length[rows, edge] + alpha * multiplier[rows, edge]
                change = -residual / (weight[usable] + alpha)
            env = env[usable]
            multiplier[env, edge] += change
            correction = change[:, None] * (delta[usable] / length[usable, None])
            for node, sign in ((left, 1), (right, -1)):
                moving = prediction.dynamic[env, node]
                rows = env[moving]
                projected[rows, node] += sign * inv_mass[rows, node, None] * correction[moving]
    multiplier[~solved] = 0
    recovered = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
    snapshot = FrameHistory(step, ids.copy(), endpoints.copy(), rest_length.copy(), compliance.copy(),
                            solved, multiplier)
    return FrameStep(prediction.predicted_position, projected, recovered, claimed, initial, snapshot)
