"""Mass-metered MPM inlets with fixed particle storage and cyclic samples."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.core.mpm_open_port.reference import _check, _records


class State(NamedTuple):
    particles: Particles
    remaining: np.ndarray
    cursor: np.ndarray


class Inlets(NamedTuple):
    mass_rate: np.ndarray
    initial: Particles
    samples: np.ndarray


class Result(NamedTuple):
    state: State
    entry_inlet: np.ndarray
    count: np.ndarray
    supplied_mass: np.ndarray
    released_mass: np.ndarray
    momentum: np.ndarray


def run(layout: Layout, state: State, inlets: Inlets, dt) -> Result:
    """Advance one frame without modifying the input records.

    dt is (env,); balances, int64 cursors and templates use (env, inlet).
    initial.particle_valid enables both supply and release. An enabled zero
    rate can drain backlog. initial.volume is reference volume per particle.
    Replace template positions with samples (env, inlet, period, xyz), starting
    at cursor. Only actual releases consume samples and mass. entry_inlet is
    -1 for untouched slots; all fluxes are per inlet, not divided by dt.
    """
    particles, remaining, cursor = state
    rate, initial, samples = inlets
    if rate.ndim != 2 or samples.ndim != 4 or not samples.shape[2]:
        raise ValueError('expected inlet matrix and nonempty sample period')
    rows = (layout.nenv, rate.shape[1])
    slots = (layout.nenv, layout.nparticle)
    dtype, period = layout.dtype, samples.shape[2]
    history = particles.history.shape[2:]
    _records(particles, slots, dtype, history)
    _records(initial, rows, dtype, history)
    _check(samples, (*rows, period, 3), dtype)
    _check(cursor, rows, np.int64)
    if ((cursor < 0) | (cursor >= period)).any():
        raise ValueError('cursor outside sample table')
    for value, shape in ((dt, (layout.nenv,)), (rate, rows), (remaining, rows)):
        _check(value, shape, dtype)
        if not np.isfinite(value).all() or (value < 0).any():
            raise ValueError('expected finite nonnegative dt, rate and balance')

    enabled = initial.particle_valid
    mass = np.where(enabled, initial.particle_mass, 1)
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError('enabled inlets require finite positive particle mass')
    supplied = np.where(enabled, rate, 0) * dt[:, None]
    available = remaining + supplied
    if not np.isfinite(available).all():
        raise OverflowError('inlet mass overflow')
    free = ~particles.particle_valid
    with np.errstate(over='ignore'):
        demand = np.minimum(np.floor(np.where(enabled, available, 0) / mass), layout.nparticle)
        demand -= demand * mass > available
    ends = np.minimum(demand.astype(np.int64).cumsum(axis=1), free.sum(axis=1, keepdims=True))
    count = np.diff(ends, axis=1, prepend=0)
    rank = free.cumsum(axis=1) - 1
    env, slot = np.nonzero(free & (rank < count.sum(axis=1, keepdims=True)))
    inlet = np.repeat(np.broadcast_to(np.arange(rows[1]), rows).ravel(), count.ravel())
    source = env, inlet
    offset = rank[env, slot] - (ends - count)[source]
    sample = (cursor[source] + offset) % period
    entry = np.full(slots, -1, dtype=np.int64)
    entry[env, slot] = inlet

    updated = Particles(*(field.copy() for field in particles))
    updated.particle_position[env, slot] = samples[env, inlet, sample]
    for field, template in zip(updated[1:], initial[1:], strict=True):
        field[env, slot] = template[source]
    released = count.astype(dtype) * mass
    momentum = np.zeros((*rows, 3), dtype=dtype)
    np.multiply(released[..., None], initial.particle_velocity, out=momentum, where=count[..., None] > 0)
    next_state = State(updated, available - released, (cursor + count) % period)
    return Result(next_state, entry, count, supplied, released, momentum)
