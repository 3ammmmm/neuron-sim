"""Piecewise-linear material length commands for unilateral cables."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.supports.cable_reel_substeps.static import BINDING as BINDING
from neuron_sim.cable.core.cable_tension_limit import reference as cable_tension_limit


class CableReelSubsteps(NamedTuple):
    length: np.ndarray
    actual_change: np.ndarray
    tension: np.ndarray
    work: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    no_response: np.ndarray
    length_history: np.ndarray
    change_history: np.ndarray
    tension_history: np.ndarray
    work_history: np.ndarray


def run(position, velocity, inv_mass, edges, length, command, min_length, max_length,
        external_force, dt, substeps, iterations, knot_times=None) -> CableReelSubsteps:
    """Advance dt in equal physical steps, each with iterations projection sweeps.

    The initial knot is length at time zero. Command holds absolute lengths
    shaped (nenv, nedge, nknots), with broadcastable leading axes. Knot times
    are increasing fractions of dt ending at 1 (uniform by default). Sample
    the original curve at each substep end, then clamp to the drum bounds.

    Histories are (nenv, substeps, nedge). Work sums signed substep work;
    actual_change is net travel. Tension and reaction are final-step loads.
    """
    if not isinstance(substeps, (int, np.integer)) or isinstance(substeps, bool) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    dtype = position.dtype
    step = np.asarray(dt, dtype=dtype) / dtype.type(substeps)
    shape = (len(position), len(edges))
    initial, lower, upper = (np.broadcast_to(np.asarray(value, dtype=dtype), shape)
                             for value in (length, min_length, max_length))
    command = np.atleast_1d(np.asarray(command, dtype=dtype))
    count = command.shape[-1]
    command = np.broadcast_to(command, (*shape, count))
    if not all(np.isfinite(value).all() for value in (initial, lower, upper, command)):
        raise ValueError('expected finite lengths, bounds and command')
    if np.any((lower < 0) | (initial < lower) | (initial > upper)):
        raise ValueError('expected 0 <= min_length <= length <= max_length')
    if knot_times is None:
        knot_times = np.linspace(0, 1, count + 1, dtype=dtype)[1:]
    times = np.asarray(knot_times, dtype=dtype)
    if (not count or times.shape != (count,) or times[-1] != 1 or times[0] <= 0
            or not np.all(np.diff(times) > 0)):
        raise ValueError('expected increasing knot fractions in (0, 1] ending at 1')

    lengths, changes, tensions, works = (np.empty((len(position), substeps, len(edges)), dtype=dtype)
                                        for _ in range(4))
    previous = initial
    for index in range(substeps):
        time = dtype.type(index + 1) / dtype.type(substeps)
        right = np.searchsorted(times, time)
        target = command[..., right]
        if time != times[right]:
            start = command[..., right - 1] if right else initial
            left_time = times[right - 1] if right else dtype.type(0)
            fraction = (time - left_time) / (times[right] - left_time)
            target = start + fraction * (target - start)
        available = np.clip(target, lower, upper)
        result = cable_tension_limit.run(position, velocity, inv_mass, edges, available,
                                         external_force, step, iterations)
        position, velocity = result.position, result.velocity
        lengths[:, index] = available
        changes[:, index] = available - previous
        tensions[:, index] = result.tension
        works[:, index] = -result.tension * changes[:, index]
        previous = available

    fixed = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), position.shape[:2]) == 0
    no_response = fixed[:, np.asarray(edges)].all(axis=-1)
    return CableReelSubsteps(previous, previous - initial, result.tension, works.sum(axis=1),
                             result.reaction, position, velocity, no_response, lengths, changes, tensions, works)
