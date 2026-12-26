"""Bounded per-segment payout and unilateral cable projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_tension_limit import reference as cable_tension_limit


class CableWinch(NamedTuple):
    length: np.ndarray
    actual_change: np.ndarray
    tension: np.ndarray
    work: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    no_response: np.ndarray


def run(position, velocity, inv_mass, edges, length, speed, min_length, max_length,
        external_force, dt, iterations) -> CableWinch:
    """Advance one step. Lengths and speeds broadcast to (nenv, nedge).

    Positive speed pays out. Feed the returned available length into the next
    step. Actual change is the bounded new length minus the old length, not
    the commanded travel. Per-edge drive work uses final tension times actual
    shortening, so loaded payout returns energy and stalled drives do no work.

    As in cable_tension_limit, fixed nodes keep position and have zero speed.
    Two fixed ends flag no_response: the drum still moves, but the segment
    generates neither a constraint load nor work. Supports balance external
    forces and any loads from other responsive edges.
    """
    dtype = position.dtype
    shape = (len(position), len(edges))
    length, speed, lower, upper = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (length, speed, min_length, max_length)
    )
    if not all(np.isfinite(value).all() for value in (length, speed, lower, upper)):
        raise ValueError('expected finite lengths, bounds and speeds')
    if np.any((lower < 0) | (length < lower) | (length > upper)):
        raise ValueError('expected 0 <= min_length <= length <= max_length')
    dt = np.asarray(dt, dtype=dtype)
    available = np.clip(length + speed * dt, lower, upper)
    actual_change = available - length
    result = cable_tension_limit.run(position, velocity, inv_mass, edges, available, external_force, dt, iterations)
    fixed = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), position.shape[:2]) == 0
    no_response = fixed[:, np.asarray(edges)].all(axis=-1)
    work = -result.tension * actual_change
    return CableWinch(available, actual_change, result.tension, work, result.reaction,
                      result.position, result.velocity, no_response)
