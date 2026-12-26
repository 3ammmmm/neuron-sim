"""Kinetic energy and sleep eligibility for runtime island assignments."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3, emit_quat_inv, emit_rotate
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sleep_island_energy',
                  ('body_island', 'mass', 'velocity', 'omega', 'inertia', 'xquat',
                   'activity_threshold', 'max_activity_threshold', 'kinematic'),
                  ('translational', 'rotational', 'island_mass', 'island_energy',
                   'activity', 'max_activity', 'candidate'))


def _specific(cx, energy, mass, active):
    denominator = cx.select(active, mass, 1.)
    result = emit_div(cx, energy, denominator)
    cx.release(denominator)
    return result


def _energies(cx, mass, velocity, omega, inertia, xquat, active):
    speed2 = emit_dot3(cx, velocity, velocity)
    half_mass = cx.binary('scale', mass, .5)
    cx.issue('mul', speed2, half_mass, speed2)
    linear = cx.select(active, speed2, 0.)
    _release(cx, speed2, half_mass)
    inverse = emit_quat_inv(cx, xquat)
    spin = emit_rotate(cx, omega, inverse)
    cx.release(inverse)
    momentum = cx.binary('mul', inertia, spin)
    work = emit_dot3(cx, spin, momentum)
    cx.issue('scale', work, work, .5)
    angular = cx.select(active, work, 0.)
    _release(cx, spin, momentum, work)
    return linear, angular


def _reduce(cx, labels, weights, energy, specific, ones):
    """Stream members in body order, updating all destination slots in parallel."""
    count = labels.shape[0]
    slots = cx.temp(count, 1)
    for index in range(count):
        row = slots.rows(index, 1)
        cx.issue('fill', row, row, index)
    total_mass, total_energy, peak = (cx.binary('fill', labels, 0.) for _ in range(3))
    for index in range(count):
        match = cx.binary('mul_rows', ones, labels.rows(index, 1))
        cx.issue('sub', match, match, slots)
        cx.issue('mul', match, match, match)
        cx.issue('le', match, match, 0.)
        for source, target in ((weights, total_mass), (energy, total_energy)):
            term = cx.binary('mul_rows', match, source.rows(index, 1))
            cx.issue('add', target, target, term)
            cx.release(term)
        value = cx.binary('mul_rows', match, specific.rows(index, 1))
        larger = cx.binary('greater', value, peak)
        cx.issue('copy_if', peak, value, larger)
        _release(cx, match, value, larger)
    cx.release(slots)
    return total_mass, total_energy, peak


def emit(cx, body_island, mass, velocity, omega, inertia, xquat, activity_threshold,
         max_activity_threshold, kinematic):
    """Borrow resident input tiles and return seven fully overwritten output tiles."""
    labels = cx.binary('copy', body_island)
    dynamic = cx.binary('ge', labels, 0.)
    movable = cx.binary('le', kinematic, 0)
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.issue('mul', dynamic, dynamic, movable)
    cx.issue('mul', dynamic, dynamic, positive)
    _release(cx, movable, positive)
    weights = cx.select(dynamic, mass, 0.)
    linear, angular = _energies(cx, mass, velocity, omega, inertia, xquat, dynamic)
    energy = cx.binary('add', linear, angular)
    specific = _specific(cx, energy, weights, dynamic)
    cx.release(dynamic)
    ones = cx.binary('fill', mass, 1.)
    total_mass, total_energy, peak = _reduce(cx, labels, weights, energy, specific, ones)
    _release(cx, labels, weights, energy, specific)
    occupied = cx.binary('greater', total_mass, zero)
    mean = _specific(cx, total_energy, total_mass, occupied)
    for value, threshold in ((mean, activity_threshold), (peak, max_activity_threshold)):
        limit = cx.binary('mul_rows', ones, threshold)
        exceeds = cx.binary('greater', value, limit)
        cx.issue('copy_if', occupied, zero, exceeds)
        _release(cx, limit, exceeds)
    candidate = cx.temp(mass.shape[0], 1, nl.int32)
    cx.issue('copy', candidate, occupied)
    _release(cx, occupied, zero, ones)
    return linear, angular, total_mass, total_energy, mean, peak, candidate


def build(m=None, G=1, *, nbody=None):
    """Specialize only the slot count and batch width, not membership or body properties."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nbody=int(m.nbody)))
    if type(nbody) is not int or nbody < 1:
        raise ValueError('expected a positive body count')
    cx = Context(G)
    inputs = (cx.temp(nbody, 1, nl.int32), cx.temp(nbody, 1), cx.temp(nbody, 3), cx.temp(nbody, 3),
              cx.temp(nbody, 3), cx.temp(nbody, 4), cx.temp(1, 1), cx.temp(1, 1), cx.temp(nbody, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(body_island, mass, velocity, omega, inertia, xquat, activity_threshold,
               max_activity_threshold, kinematic):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (body_island, mass, velocity, omega, inertia, xquat, activity_threshold,
                   max_activity_threshold, kinematic)
        for idx in range(len(sources)):
            nisa.dma_copy(dst=slots[idx], src=sources[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    physical = (np.int32,) + (np.float32,) * 7 + (np.int32,)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], physical)
