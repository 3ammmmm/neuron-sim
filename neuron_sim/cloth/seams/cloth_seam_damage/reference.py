"""Irreversible overload damage for cloth edge stitches."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam


class ClothSeamDamage(NamedTuple):
    trial_force: np.ndarray
    damage: np.ndarray
    failed: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray


def advance(position, velocity, edges, coordinate, stiffness, damping, strength,
            rate, dt, damage=0.0, rest_gap=0.0, active=True, reset=False) -> ClothSeamDamage:
    """Advance one step, passing the returned damage as the next history.

    Geometry and trial spring/dashpot forces follow cloth_seam. Both force
    pairs have shape (env, seam, side, 3); node_force matches position.
    Strength (>0), rate (>=0, inverse time), dt (>=0), damage in [0, 1]
    and boolean masks broadcast to (env, seam). Reset clears selected
    history before loading. Inactive rows freeze that history and exert
    no force. Active rows retain trial diagnostics even after failure.

    Damage accumulates dt * rate * max(|trial| / strength - 1, 0), capped
    at one; a NaN trial force adds no damage. Remaining integrity scales both sides immediately. Only the
    scalar history persists; topology and all input arrays are read-only.
    """
    trial = cloth_seam(position, velocity, edges, coordinate, stiffness, damping,
                       rest_gap, active=active).point_force
    shape = trial.shape[:2]
    reset = np.broadcast_to(reset, shape)
    if reset.dtype != np.bool_:
        raise TypeError('expected a boolean reset mask')

    def field(value):
        array = np.broadcast_to(np.asarray(value, dtype=trial.dtype), shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative damage parameters and history')
        return array

    strength = field(strength)
    history = field(damage)
    if np.any(strength == 0) or np.any(history > 1):
        raise ValueError('expected positive strength and damage in [0, 1]')
    # fmax turns a NaN overload into zero, as the kernel's select does, so a
    # diverged row keeps a finite history instead of refusing the batch.
    overload = np.fmax(np.linalg.norm(trial[:, :, 0], axis=-1) / strength - 1, 0)
    updated = np.minimum(1, np.where(reset, 0, history) + field(dt) * field(rate) * overload)
    pair = trial * (1 - updated)[..., None, None]
    fraction = np.broadcast_to(np.asarray(coordinate, dtype=trial.dtype), trial.shape[1:3])
    weights = np.stack((1 - fraction, fraction), axis=-1)
    nodes = np.zeros_like(position)
    np.add.at(nodes, (slice(None), np.asarray(edges)), weights[..., None] * pair[..., None, :])
    return ClothSeamDamage(trial, updated, updated == 1, pair, nodes)
