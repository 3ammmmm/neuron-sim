"""Delayed MPM box ports with a stable per-environment return queue."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_open_port import reference as port
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_layout import Layout


class Ports(NamedTuple):
    inlet: np.ndarray
    delay: np.ndarray
    origin: np.ndarray
    basis: np.ndarray
    velocity: np.ndarray


class Queue(NamedTuple):
    particles: Particles
    scalar: np.ndarray
    identity: np.ndarray
    due: np.ndarray
    outlet: np.ndarray
    inlet: np.ndarray
    momentum: np.ndarray


class State(NamedTuple):
    domain: port.State
    identity: np.ndarray
    queue: Queue


class Balance(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray


class Result(NamedTuple):
    state: State
    duplicate: np.ndarray
    exit_face: np.ndarray
    entry_face: np.ndarray
    outgoing: port.Flux
    incoming: port.Flux
    domain: Balance
    queued: Balance
    external: Balance


def initialize(domain: port.State, capacity=None) -> State:
    """Start with slot numbers as persistent IDs and an empty fixed-width queue."""
    valid = domain.particles.particle_valid
    nenv, width = valid.shape
    shape = (nenv, width if capacity is None else capacity)

    def empty(field):
        return np.zeros(shape + field.shape[2:], field.dtype)

    particles = Particles(*map(empty, domain.particles))
    queue = Queue(particles, empty(domain.scalar), np.full(shape, -1, np.int64), np.full(shape, -1, np.int64),
                  np.full(shape, -1, np.int32), np.full(shape, -1, np.int32), empty(particles.particle_velocity))
    return State(domain, np.where(valid, np.arange(width, dtype=np.int64), -1), queue)


def _validate(layout, state, before, bounds, ports, step):
    domain, identity, queue = state
    nenv, dtype = layout.nenv, layout.dtype
    slots = (nenv, layout.nparticle)
    if queue.due.ndim != 2 or domain.scalar.ndim != 3:
        raise ValueError('expected queue matrix and scalar channels')
    rows = (nenv, queue.due.shape[1])
    faces = (nenv, 6)
    for records, scalar, ids, shape in ((domain.particles, domain.scalar, identity, slots),
                                       (queue.particles, queue.scalar, queue.identity, rows)):
        port._records(records, shape, dtype, domain.particles.history.shape[2:])
        port._check(scalar, (*shape, domain.scalar.shape[-1]), dtype)
        port._check(ids, shape, np.int64)
    port._check(domain.generation, slots, np.int64)
    port._check(domain.last_step, (nenv,), np.int64)
    port._check(step, (nenv,), np.int64)
    port._check(before, (*slots, 3), dtype)
    port._check(bounds, (nenv, 2, 3), dtype)
    port._check(queue.due, rows, np.int64)
    port._check(queue.momentum, (*rows, 3), dtype)
    port._check(queue.outlet, rows, np.int32)
    port._check(queue.inlet, rows, np.int32)
    port._check(ports.inlet, faces, np.int32)
    port._check(ports.delay, faces, np.int64)
    port._check(ports.origin, (*faces, 3), dtype)
    port._check(ports.velocity, (*faces, 3), dtype)
    port._check(ports.basis, (*faces, 3, 3), dtype)
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise ValueError('expected finite ordered box bounds')
    if (step < 0).any() or (step < domain.last_step).any() or (domain.generation < 0).any():
        raise ValueError('stale step or negative counter')
    if (ports.delay < 0).any() or (ports.inlet < -1).any() or (ports.inlet >= 6).any():
        raise ValueError('invalid delay or paired face')
    ids = np.sort(np.concatenate((np.where(domain.particles.particle_valid, identity, -1), queue.identity), axis=1))
    occupied = queue.particles.particle_valid
    if (identity[domain.particles.particle_valid] < 0).any() or ((queue.identity >= 0) != occupied).any():
        raise ValueError('missing particle identity')
    if ((queue.due >= 0) != occupied).any() or (occupied & ((queue.inlet < 0) | (queue.inlet >= 6))).any():
        raise ValueError('invalid queued event')
    if ((ids[:, 1:] >= 0) & (ids[:, 1:] == ids[:, :-1])).any():
        raise ValueError('duplicate particle identity')


def _departures(domain, exit_face, ports, step):
    particles = domain.particles
    env, slot = np.nonzero(exit_face >= 0)
    source = env, exit_face[env, slot]
    target = env, ports.inlet[source]
    delay = ports.delay[source]
    if (delay > np.iinfo(np.int64).max - step[env]).any():
        raise OverflowError('release step exhausted')
    due = np.full(exit_face.shape, -1, np.int64)
    due[env, slot] = step[env] + delay
    inlet = np.full(exit_face.shape, -1, np.int32)
    inlet[env, slot] = target[1]
    rotation = ports.basis[target] @ ports.basis[source].swapaxes(-1, -2)

    def transform(field, frame):
        result = field.copy()
        relative = field[env, slot] - frame[source]
        result[env, slot] = frame[target] + (rotation @ relative[..., None])[..., 0]
        return result

    mapped = particles._replace(particle_position=transform(particles.particle_position, ports.origin),
                                particle_velocity=transform(particles.particle_velocity, ports.velocity),
                                particle_valid=exit_face >= 0)
    momentum = np.zeros_like(particles.particle_velocity)
    momentum[env, slot] = particles.particle_mass[env, slot, None] * particles.particle_velocity[env, slot]
    return mapped, due, inlet, momentum


def run(layout: Layout, state: State, before, bounds, ports: Ports, step) -> Result:
    """Settle post-advection particles once per int64 step, without mutating inputs.

    Per (env, face) in -x,+x,-y,+y,-z,+z order, inlet=-1 closes an outlet.
    Supply orthonormal local-to-world bases, origins and translational velocities
    mapping outward travel to inward travel. Freeze the return pose at departure;
    material history (including affine and F) travels unchanged. Queue momentum
    stays in the departure frame until injection. External is the step impulse,
    domain and queued are closing inventories. Carry result.state to the next call.
    """
    _validate(layout, state, before, bounds, ports, step)
    domain, identity, queue = state
    particles, scalar, generation, last = domain
    duplicate = step == last
    live = particles.particle_valid & ~duplicate[:, None]
    _, face = port._exits(before, particles.particle_position, live, bounds, ports.inlet >= 0)
    mapped, due, inlet, momentum = _departures(domain, face, ports, step)
    free = (~particles.particle_valid | (face >= 0)) & ~duplicate[:, None]
    deadlines = np.concatenate((queue.due, due), axis=1)
    valid = deadlines >= 0
    order = np.lexsort((deadlines, ~valid), axis=1)
    eligible = valid & (deadlines <= step[:, None])
    served = np.minimum(eligible.sum(axis=1), free.sum(axis=1))
    pending = valid.sum(axis=1) - served
    if (pending > queue.due.shape[1]).any():
        raise ValueError(f'queue needs capacity {pending.max()}')
    dest = np.nonzero(free & (free.cumsum(axis=1) <= served[:, None]))
    rank = np.arange(order.shape[1])
    source = dest[0], order[rank < served[:, None]]
    waiting = np.nonzero(np.arange(queue.due.shape[1]) < pending[:, None])
    retained = waiting[0], order[waiting[0], waiting[1] + served[waiting[0]]]

    def split(old, new, fill=0):
        pool = np.concatenate((old, new), axis=1)
        rest = np.full_like(old, fill)
        rest[waiting] = pool[retained]
        return pool[source], rest

    def settle(current, old, new, fill=0):
        arrivals, rest = split(old, new, fill)
        updated = current.copy()
        updated[free] = fill
        updated[dest] = arrivals
        return updated, rest

    fields = [settle(*triple) for triple in zip(particles, queue.particles, mapped, strict=True)]
    active, delayed = map(Particles._make, zip(*fields, strict=True))
    values, queued_values = settle(scalar, queue.scalar, scalar)
    ids, queued_ids = settle(identity, queue.identity, identity, -1)
    arrival, queued_inlet = split(queue.inlet, inlet, -1)
    entry = np.full_like(inlet, -1)
    entry[dest] = arrival
    original, queued_momentum = split(queue.momentum, momentum)
    next_queue = Queue(delayed, queued_values, queued_ids, split(queue.due, due, -1)[1],
                       split(queue.outlet, face.astype(np.int32), -1)[1], queued_inlet, queued_momentum)
    if (generation[dest] == np.iinfo(np.int64).max).any():
        raise OverflowError('slot generation exhausted')
    generations = generation.copy()
    generations[dest] += 1
    updated = State(port.State(active, values, generations, step.copy()), ids, next_queue)
    mass = np.where(active.particle_valid, active.particle_mass, 0)
    velocity = np.where(active.particle_valid[..., None], active.particle_velocity, 0)
    current = mass[..., None] * velocity
    impulse = np.zeros((layout.nenv, 3), layout.dtype)
    np.add.at(impulse, dest[0], current[dest] - original)
    return Result(updated, duplicate, face, entry,
                  port._flux(particles, scalar, face), port._flux(active, values, entry),
                  Balance(mass.sum(axis=1), current.sum(axis=1)),
                  Balance(delayed.particle_mass.sum(axis=1), queued_momentum.sum(axis=1)),
                  Balance(np.zeros(layout.nenv, layout.dtype), impulse))
