"""Dynamic linear-density cable attachments and per-slot momentum transfer."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class CableDistributedMass(NamedTuple):
    coverage: np.ndarray
    segment_mass: np.ndarray
    mass_moment: np.ndarray
    attached_mass: np.ndarray
    node_mass: np.ndarray
    inv_mass: np.ndarray
    velocity: np.ndarray
    fixed_impulse: np.ndarray


BINDING = Binding(
    'cable_distributed_mass',
    ('arc', 'base_mass', 'velocity', 'previous', 'current', 'velocity_in', 'velocity_out', 'fixed'),
    (*CableDistributedMass._fields, 'invalid_momentum'),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _clip(cx, point, left, right):
    below = cx.binary('greater', left, point)
    result = cx.select(below, left, point)
    cx.release(below)
    above = cx.binary('greater', point, right)
    cx.issue('copy_if', result, right, above)
    cx.release(above)
    return result


def _pair(cx, first, second, low_weight, high_weight):
    result = cx.binary('mul', first, low_weight)
    term = cx.binary('mul', second, high_weight)
    cx.issue('add', result, result, term)
    cx.release(term)
    return result


def _integrate(cx, left, right, inverse, interval, outputs=None):
    count = left.shape[0]
    ones = cx.binary('fill', left, 1.)
    start, end = (cx.binary('mul_rows', ones, interval.cols(index)) for index in range(2))
    cx.release(ones)
    lower = _clip(cx, start, left, right)
    upper = _clip(cx, end, left, right)
    width = cx.binary('sub', upper, lower)
    covered = cx.binary('greater', upper, lower)
    length = cx.binary('sub', interval.cols(1), interval.cols(0))
    present = cx.binary('greater', interval.cols(1), interval.cols(0))
    inv_length = prim_recip.emit_recip_or(cx, length, present, 0., seed=_vector_recip, steps=0)
    cx.release(length)
    cx.release(present)

    def density(point):
        sample = cx.select(covered, point, start)
        first = cx.binary('sub', end, sample)
        last = cx.binary('sub', sample, start)
        cx.release(sample)
        for part, column in ((first, 2), (last, 3)):
            cx.issue('mul_rows', part, part, inv_length)
            cx.issue('mul_rows', part, part, interval.cols(column))
        cx.issue('add', first, first, last)
        cx.release(last)
        return first

    low, high = density(lower), density(upper)
    for tile in (start, end, covered, inv_length):
        cx.release(tile)
    if outputs is not None:
        coverage, mass, moment = outputs
        cx.issue('copy', coverage, width)
        cx.issue('add', mass, low, high)
        cx.issue('mul', mass, mass, width)
        cx.issue('scale', mass, mass, .5)

    def weight(first, second):
        result = cx.binary('scale', first, 2.)
        cx.issue('add', result, result, second)
        cx.issue('mul', result, result, width)
        cx.issue('scale', result, result, 1. / 6.)
        return result

    low_weight, high_weight = weight(low, high), weight(high, low)
    for tile in (width, low, high):
        cx.release(tile)
    if outputs is not None:
        integral = _pair(cx, lower, upper, low_weight, high_weight)
        cx.issue('copy', moment, integral)
        cx.release(integral)
    nodal = cx.temp(count + 1, 1)
    cx.issue('fill', nodal, nodal, 0.)
    for offset, anchor in enumerate((right, left)):
        first, second = (cx.binary('sub', point, anchor) if offset else cx.binary('sub', anchor, point)
                         for point in (lower, upper))
        share = _pair(cx, first, second, low_weight, high_weight)
        cx.issue('mul', share, share, inverse)
        target = nodal.rows(offset, count)
        cx.issue('add', target, target, share)
        for tile in (first, second, share):
            cx.release(tile)
    for tile in (lower, upper, low_weight, high_weight):
        cx.release(tile)
    return nodal


def emit(cx):
    arc, base, velocity, previous, current, incoming, outgoing, fixed = (cx.fields[key] for key in BINDING.reads)
    nodes, slots = arc.shape[0], current.shape[0]
    count = nodes - 1
    left, right = arc.rows(0, count), arc.rows(1, count)
    span = cx.binary('sub', right, left)
    inverse = prim_recip.emit_recip(cx, span, seed=_vector_recip, steps=0)
    cx.release(span)
    segments = tuple(cx.temp(slots * count, 1) for _ in range(3))
    attached = cx.binary('fill', base, 0.)
    impulse = cx.binary('fill', velocity, 0.)
    ones = cx.binary('fill', base, 1.)
    for slot in range(slots):
        outputs = tuple(tile.rows(slot * count, count) for tile in segments)
        old = _integrate(cx, left, right, inverse, previous.rows(slot, 1))
        new = _integrate(cx, left, right, inverse, current.rows(slot, 1), outputs)
        cx.issue('add', attached, attached, new)
        gain = cx.binary('greater', new, old)
        delta = cx.binary('sub', new, old)
        cx.release(old)
        cx.release(new)
        for axis in range(3):
            carrier = cx.binary('mul_rows', ones, outgoing.rows(slot, 1).cols(axis))
            arrival = cx.binary('mul_rows', ones, incoming.rows(slot, 1).cols(axis))
            cx.issue('copy_if', carrier, arrival, gain)
            cx.release(arrival)
            cx.issue('sub', carrier, carrier, velocity.cols(axis))
            cx.issue('mul', carrier, carrier, delta)
            cx.issue('add', impulse.cols(axis), impulse.cols(axis), carrier)
            cx.release(carrier)
        cx.release(delta)
        cx.release(gain)
    cx.release(inverse)
    cx.release(ones)
    mass = cx.binary('add', base, attached)
    free = cx.binary('lt', fixed, 1.)
    zero = cx.binary('le', mass, 0.)
    invalid = cx.binary('mul', zero, free)
    active = cx.binary('sub', free, invalid)
    cx.release(zero)
    cx.release(free)
    inv_mass = prim_recip.emit_recip_or(cx, mass, active, 0., seed=_vector_recip, steps=0)
    changed = cx.binary('fill', mass, 0.)
    for axis in range(3):
        bits = cx.binary('mask_bits', impulse.cols(axis), 0x7fffffff)
        cx.issue('copy_if', changed, bits, bits)
        cx.release(bits)
    moving = cx.select(changed, active, 0.)
    error = cx.select(changed, invalid, 0.)
    for tile in (changed, invalid, active):
        cx.release(tile)
    updated = cx.binary('copy', velocity)
    reaction = cx.binary('fill', velocity, 0.)
    for axis in range(3):
        work = cx.binary('mul', impulse.cols(axis), inv_mass)
        cx.issue('add', work, velocity.cols(axis), work)
        cx.issue('copy_if', updated.cols(axis), work, moving)
        cx.issue('sub', work, reaction.cols(axis), impulse.cols(axis))
        cx.issue('copy_if', reaction.cols(axis), work, fixed)
        cx.release(work)
    cx.release(moving)
    cx.release(impulse)
    results = (*segments, attached, mass, inv_mass, updated, reaction, error)
    cx.fields.update(zip(BINDING.writes, results, strict=True))


def build(nnode, nslot, G=1):
    if type(nnode) is not int or nnode < 2 or type(nslot) is not int or nslot < 1:
        raise ValueError('expected at least two nodes and one physical slot')
    cx = _conv.Context(G)
    sizes = ((nnode, 1), (nnode, 1), (nnode, 3), (nslot, 4), (nslot, 4), (nslot, 3), (nslot, 3), (nnode, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(arc, base_mass, velocity, previous, current, velocity_in, velocity_out, fixed):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (arc, base_mass, velocity, previous, current, velocity_in, velocity_out, fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], (np.float32,) * 7 + (np.int32,))


def _pack(arc, base_mass, velocity, previous, current, velocity_in, velocity_out, fixed=False):
    if velocity.ndim != 3 or velocity.shape[-1] != 3 or velocity.dtype != np.float32:
        raise ValueError('expected float32 velocity (nenv, nnode, 3)')
    shape = velocity.shape[:2]
    nenv, nodes = shape

    def field(value, size):
        array = np.broadcast_to(np.asarray(value, np.float32), size)
        if not np.isfinite(array).all():
            raise ValueError('expected finite inputs')
        return array

    grid, base = field(arc, shape), field(base_mass, shape)
    mask = np.broadcast_to(fixed, shape)
    if nodes < 2 or not (grid[:, 1:] > grid[:, :-1]).all():
        raise ValueError('expected strictly increasing material coordinates')
    if mask.dtype != np.bool_ or not (base >= 0).all() or not np.isfinite(velocity).all():
        raise ValueError('expected boolean fixed, nonnegative base mass and finite velocity')
    tables = np.asarray(previous), np.asarray(current)
    if any(table.ndim not in (2, 3) or table.shape[-1] != 4 for table in tables):
        raise ValueError('expected intervals with four columns')
    slots = tables[0].shape[-2]
    if slots != tables[1].shape[-2]:
        raise ValueError('expected matching attachment slots')
    old, new = (field(table, (nenv, slots, 4)) for table in tables)
    if not all((table[..., 1] >= table[..., 0]).all() and (table[..., 2:] >= 0).all() for table in (old, new)):
        raise ValueError('expected ordered intervals and nonnegative densities')
    incoming, outgoing = (field(speed, (nenv, slots, 3)) for speed in (velocity_in, velocity_out))
    if not slots:
        old = new = np.zeros((nenv, 1, 4), np.float32)
        incoming = outgoing = np.zeros((nenv, 1, 3), np.float32)
    segments = (nenv, max(slots, 1), nodes - 1)
    buffers = (np.empty(size, np.float32) for size in (segments,) * 3 + (shape,) * 3 + (velocity.shape, shape))
    return _Data(nenv, velocity.dtype, grid, base, velocity, old, new, incoming, outgoing, mask, *buffers)


def run(arc, base_mass, velocity, previous, current, velocity_in, velocity_out, fixed=False):
    """Simulate the float32 attachment update, keeping empty logical tables empty."""
    data = _pack(arc, base_mass, velocity, previous, current, velocity_in, velocity_out, fixed)
    result = build(data.arc.shape[1], data.current.shape[1]).simulate(data)
    if any(result.invalid_momentum.flat):
        raise ValueError('massless free node cannot retain momentum')
    slots = np.shape(current)[-2]
    return CableDistributedMass(result.coverage[:, :slots], result.segment_mass[:, :slots],
                                result.mass_moment[:, :slots], result.attached_mass, result.node_mass,
                                result.inv_mass, result.velocity, result.fixed_impulse)
