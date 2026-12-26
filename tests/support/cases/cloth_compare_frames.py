"""Host-only four-node comparison frames. Pass PARAMETERS and a frame entry to step_cloth.enable."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.types import Data
from tests.support.cases.cloth_cycle_reference import _fold, _triangle

DT = 1 / 32
CREASE = dict(yield_min=-.125, yield_max=.125, stiffness=.75, damping=.0625)
SEAM = dict(stiffness=1., damping=.125, strength=.125, rate=4., dt=DT, rest_gap=[1., -1.5, 0.])
PARAMETERS = dict(dt=DT, lame_lambda=1., lame_mu=1.25, crease=CREASE, seam=SEAM)
PHASES = ('load', 'hold', 'hold', 'hold', 'unload', 'reset', 'free')


@dataclass(frozen=True)
class Frame:
    phase: str
    reset_ids: np.ndarray
    entry: Data
    expected: Data
    thresholds: int


def panel(nenv):
    """Return a cloth step model and pre-load snapshot with distinct material histories."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
    binding = cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2], [1, 0, 3]]), 1., 2., 4,
                         fixed=[True, False, True, False], seam_sides=[[[0, 2], [1, 2]]], coordinate=.25)
    model = state.bind(binding)
    ids = np.arange(nenv)
    batch = cloth.create(binding, ids)
    tag = (ids[:, None, None] + 1) / (8 * (nenv + 1)) + np.arange(2)[None, :, None] / 8
    batch.previous[:] = tag
    batch.reversal[:] = -tag
    batch.damage[:] = tag / 2
    batch.direction[:] = [1, -1, 1]
    batch.plastic_stretch[:] = 1 + tag
    batch.seam_damage[:, 0] = (ids % 4) * .21875
    return model, state.pack(model, batch)


def _copy(data):
    return data.replace(**{name: getattr(data, name).copy() for name in state.STATE + state.SCRATCH})


def _reset_rows(ids):
    return ids % 3 == 0


def prepare(model, previous, phase):
    """Apply only the phase event to a prior exit, including an actual runner's exit.

    Unloading removes the imposed offset, not the accumulated motion. Reset IDs
    recover model motion, topology and histories with cleared scratch; all other
    rows inherit every field. No other phase resets a broken stitch.
    """
    ids = previous.env_id
    entry = _copy(previous)
    if phase == 'reset':
        selected = _reset_rows(ids)
        clean = state.pack(model, cloth.create(model.binding, ids[selected]))
        for name in state.STATE + state.SCRATCH:
            getattr(entry, name)[selected] = getattr(clean, name)
    elif phase in ('load', 'unload'):
        sign = 1 if phase == 'load' else -1
        entry.position[:, 1, 0] += sign * (1 + ids % 5) / 32
        entry.position[:, 3, 2] += sign * (.375 + (ids % 7) / 64)
    elif phase not in PHASES:
        raise ValueError(phase)
    return entry


def replay(model, entry):
    """One independent panel step from the supplied post-event entry, ignoring scratch.

    Evaluate in float64, rounding only at the float32 frame boundary. Return
    the committed snapshot and the number of near-threshold failure decisions.
    """
    result = _copy(entry)
    position = entry.position.astype(float)
    velocity = entry.velocity.astype(float)
    rows = np.arange(entry.nenv)
    total = np.zeros_like(position)
    for slot, face in enumerate(model.binding.initial.faces):
        nodes = entry.faces[:, slot]
        corners = _triangle(model.reference[face].astype(float), position[rows[:, None], nodes],
                            PARAMETERS['lame_lambda'], PARAMETERS['lame_mu'])
        result.triangle_force[:, slot] = corners
        total[rows[:, None], nodes] += corners

    hinge = (rows[:, None], entry.hinges[:, 0])
    angle, gradient = _fold(position[hinge])
    trial = angle - entry.rest_angle[:, 0]
    elastic = np.clip(trial, CREASE['yield_min'], CREASE['yield_max'])
    result.rest_angle[:, 0] = angle - elastic
    speed = (velocity[hinge] * gradient).sum(axis=(1, 2))
    moment = CREASE['stiffness'] * elastic + CREASE['damping'] * speed
    bend = -moment[:, None, None] * gradient
    result.bending_force[:, 0] = bend
    total[hinge] += bend

    ends = entry.seam_edges[:, 0].reshape(-1, 4)
    first, second = model.binding.coordinate[0].astype(float)
    weights = np.array([first - 1, -first, 1 - second, second])
    stitch = (rows[:, None], ends)
    gap = weights @ position[stitch] - SEAM['rest_gap']
    tension = SEAM['stiffness'] * gap + SEAM['damping'] * (weights @ velocity[stitch])
    live = entry.seam_active[:, 0]
    overload = np.maximum(np.linalg.norm(tension, axis=1) / SEAM['strength'] - 1, 0)
    candidate = entry.seam_damage[:, 0] + live * SEAM['dt'] * SEAM['rate'] * overload
    thresholds = np.count_nonzero(live & (abs(candidate - 1) < 32 * np.finfo(np.float32).eps))
    result.seam_damage[:, 0] = np.minimum(candidate, 1)
    result.seam_active[:, 0] = live & (candidate < 1)
    pair = tension * np.where(live, np.maximum(1 - candidate, 0), 0)[:, None]
    result.point_force[:, 0] = np.stack((pair, -pair), axis=1)
    external = np.zeros_like(position)
    external[stitch] = -weights[:, None] * pair[:, None]
    result.external_force[:] = external
    total += external
    result.total_force[:] = total
    fixed = entry.fixed[..., None]
    result.reaction[:] = np.where(fixed, -total, 0)
    next_velocity = np.where(fixed, 0, velocity + DT * total / entry.mass[..., None])
    result.velocity[:] = next_velocity
    result.position[:] = position + DT * next_velocity
    return result, thresholds


def frames(model, initial):
    """Generate an independent trajectory without sharing arrays with earlier frames."""
    previous = initial
    for phase in PHASES:
        entry = prepare(model, previous, phase)
        expected, thresholds = replay(model, entry)
        reset_ids = entry.env_id[_reset_rows(entry.env_id)] if phase == 'reset' else entry.env_id[:0].copy()
        previous = _copy(expected)
        yield Frame(phase, reset_ids, entry, expected, thresholds)
