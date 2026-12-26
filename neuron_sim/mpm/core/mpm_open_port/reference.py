"""Fixed-capacity MPM box ports. Face order: -x, +x, -y, +y, -z, +z."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_layout import Layout


class State(NamedTuple):
    particles: Particles
    scalar: np.ndarray
    generation: np.ndarray
    last_step: np.ndarray


class Requests(NamedTuple):
    particles: Particles
    scalar: np.ndarray
    face: np.ndarray
    count: np.ndarray


class Flux(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray
    scalar: np.ndarray


class Result(NamedTuple):
    state: State
    duplicate: np.ndarray
    crossings: np.ndarray
    exit_face: np.ndarray
    entry_request: np.ndarray
    remaining: np.ndarray
    outgoing: Flux
    incoming: Flux
    active_slot: np.ndarray
    active_count: np.ndarray


def _check(value, shape, dtype):
    if value.shape != shape:
        raise ValueError(f'expected shape {shape}, got {value.shape}')
    if value.dtype != dtype:
        raise TypeError(f'expected {dtype}, got {value.dtype}')


def _records(records, shape, dtype, history_shape):
    tails = ((3,), (3,), (), (), (), (), (3, 3), (3, 3), history_shape)
    for name, field, tail in zip(Particles._fields, records, tails, strict=True):
        kind = {'particle_valid': bool, 'material': np.int32}.get(name, dtype)
        _check(field, shape + tail, kind)


def _exits(before, after, live, bounds, opened):
    before = np.where(live[..., None], before, 0)
    after = np.where(live[..., None], after, 0)
    inside = ((before >= bounds[:, None, 0]) & (before <= bounds[:, None, 1])).all(-1)
    distance = bounds[:, None].swapaxes(-1, -2) - before[..., None]
    travel = (after - before)[..., None]
    cross = np.stack((after < bounds[:, None, 0], after > bounds[:, None, 1]), axis=-1)
    cross &= (live & inside)[..., None, None]
    time = np.full_like(distance, np.inf)
    np.divide(distance, travel, out=time, where=cross)
    time = time.reshape(*live.shape, 6)
    cross = cross.reshape(time.shape)
    hit = cross & opened[:, None] & (time == time.min(-1, keepdims=True))
    return cross, np.where(hit.any(-1), hit.argmax(-1), -1)


def _claim(free, opened, requests):
    face, count = requests.face, requests.count
    enabled = np.take_along_axis(opened, face.clip(0, 5), axis=1)
    eligible = requests.particles.particle_valid & (face >= 0) & (face < 6) & enabled
    demand = np.where(eligible, np.minimum(count, free.shape[1]), 0)
    ends = np.minimum(demand.cumsum(axis=1), free.sum(axis=1, keepdims=True))
    served = np.diff(ends, axis=1, prepend=0)
    entry = np.full(free.shape, -1, dtype=np.intp)
    claimed = free & (free.cumsum(axis=1) <= served.sum(axis=1, keepdims=True))
    rows = np.broadcast_to(np.arange(count.shape[1]), count.shape)
    entry[claimed] = np.repeat(rows.ravel(), served.ravel())
    return entry, count - served


def _flux(records, scalar, face):
    env, slot = np.nonzero(face >= 0)
    target = env, face[env, slot]
    mass = records.particle_mass[env, slot]

    def reduce(amount):
        total = np.zeros((len(face), 6, *amount.shape[1:]), dtype=mass.dtype)
        np.add.at(total, target, amount)
        return total

    return Flux(reduce(mass), reduce(mass[:, None] * records.particle_velocity[env, slot]),
                reduce(mass[:, None] * scalar[env, slot]))


def run(layout: Layout, state: State, before, bounds, opened, requests: Requests, step) -> Result:
    """Settle a committed batch once per environment and step, without modifying inputs.

    bounds is (env, lower/upper, xyz), opened is (env, 6). A segment starting
    in the closed box must end strictly outside. Report all crossed planes,
    but charge only the first boundary hit (lowest open face on exact ties).
    A closed earlier hit belongs to the wall solver. Exit events use old slot order.

    Each valid (env, request) supplies count copies of a complete spawn record
    on its designated open port. Positions are supplied by the emitter. Match
    in request order to ascending free slots. Carry remaining as next count.
    Scalar channels are intensive (env, slot/request, channel); both ledgers
    report positive transported mass, vector momentum and mass times scalar.
    Step and last_step are int64 vectors; initialize last_step to -1. Repeating
    a committed step leaves state and supplied balances alone. -1 pads indices.
    """
    particles, scalar, generation, last = state
    templates, values, face, count = requests
    nenv, capacity, dtype = layout.nenv, layout.nparticle, layout.dtype
    slots = (nenv, capacity)
    if count.ndim != 2 or scalar.ndim != 3:
        raise ValueError('expected request matrix and scalar channels')
    rows = (nenv, count.shape[1])
    history = particles.history.shape[2:]
    _records(particles, slots, dtype, history)
    _records(templates, rows, dtype, history)
    _check(before, (*slots, 3), dtype)
    _check(bounds, (nenv, 2, 3), dtype)
    _check(opened, (nenv, 6), bool)
    _check(scalar, (*slots, scalar.shape[-1]), dtype)
    _check(values, (*rows, scalar.shape[-1]), dtype)
    _check(generation, slots, np.int64)
    _check(last, (nenv,), np.int64)
    _check(step, (nenv,), np.int64)
    _check(face, rows, np.int32)
    _check(count, rows, np.int64)
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise ValueError('expected finite ordered box bounds')
    if (step < last).any() or (step < 0).any() or (generation < 0).any() or (count < 0).any():
        raise ValueError('stale step or negative counter')

    duplicate = step == last
    live = particles.particle_valid & ~duplicate[:, None]
    crossings, exit_face = _exits(before, particles.particle_position, live, bounds, opened)
    outgoing = _flux(particles, scalar, exit_face)
    keep = particles.particle_valid & (exit_face < 0)
    clear = ~keep & ~duplicate[:, None]
    entry, remaining = _claim(clear, opened, requests)

    dest = np.nonzero(entry >= 0)
    source = dest[0], entry[dest]

    def rebuild(old, new):
        result = old.copy()
        result[clear] = 0
        result[dest] = new[source]
        return result

    records = Particles(*(rebuild(old, new) for old, new in zip(particles, templates, strict=True)))
    updated = rebuild(scalar, values)
    if (generation[dest] == np.iinfo(np.int64).max).any():
        raise OverflowError('slot generation exhausted')
    next_generation = generation.copy()
    next_generation[dest] += 1
    next_state = State(records, updated, next_generation, step.copy())
    entry_face = np.full_like(entry, -1)
    entry_face[dest] = face[source]
    incoming = _flux(records, updated, entry_face)
    active_count = records.particle_valid.sum(axis=1)
    active_slot = np.full_like(entry, -1)
    active_slot[np.arange(capacity) < active_count[:, None]] = np.nonzero(records.particle_valid)[1]
    return Result(next_state, duplicate, crossings, exit_face, entry, remaining, outgoing, incoming,
                  active_slot, active_count)
