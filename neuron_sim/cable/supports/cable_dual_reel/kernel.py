"""Two runtime reel commands sharing a material span and one ordered projection."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_tension_limit import kernel as cable_tension_limit
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cable.supports.cable_dual_reel.static import BINDING, CableDualReel, State
from neuron_sim.types import make_data_class

_INPUTS = BINDING.reads + ('dt',)
_Data = make_data_class(_INPUTS + CableDualReel._fields[1:])


def _orient(cx, source):
    rows, width = source.shape
    result = cx.binary('copy', source)
    for row in range(rows):
        if row != rows - row - 1:
            for col in range(width):
                cx.issue('copy_if', result.rows(row, 1).cols(col), source.rows(rows - row - 1, 1).cols(col),
                         cx.fields['reverse'])
    return result


def _clip(cx, value, lower, upper):
    for left, right, limit in ((lower, value, lower), (value, upper, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', value, limit, outside)
        cx.release(outside)


def _ration(cx, amounts, demand, available):
    scarce = cx.binary('greater', demand, available)
    inverse = emit_recip_or(cx, demand, scarce, 0., seed=cable_tension_limit._exact, steps=0)
    cx.issue('mul', inverse, inverse, available)
    scale = cx.select(scarce, inverse, 1.)
    cx.issue('mul_rows', amounts, amounts, scale)
    for tile in (available, inverse, scale, scarce):
        cx.release(tile)


def _allocate(cx):
    fields = cx.fields
    old, capacity = fields['deployed'], fields['capacity']
    command = cx.binary('copy', fields['request'])
    lower = cx.binary('neg', fields['travel'])
    _clip(cx, command, lower, fields['travel'])
    cx.release(lower)
    negative = cx.binary('lt', command, 0.)
    draw = cx.select(negative, command, 0.)
    cx.issue('neg', draw, draw)
    feed = cx.binary('add', command, draw)
    cx.release(negative)
    cx.release(command)
    payout, takeup = [cx.binary('add', pair.rows(0, 1), pair.rows(1, 1)) for pair in (feed, draw)]
    reserve = cx.binary('sub', capacity, old)
    cx.issue('add', reserve, reserve, takeup)
    _ration(cx, feed, payout, reserve)
    _ration(cx, draw, takeup, cx.binary('add', old, payout))
    actual = fields['actual_change'] = cx.binary('sub', feed, draw)
    span = fields['deployed'] = cx.binary('sub', payout, takeup)
    cx.issue('add', span, old, span)
    zero = cx.binary('fill', span, 0.)
    _clip(cx, span, zero, capacity)
    fields['remaining'] = cx.binary('sub', capacity, span)
    for tile in (zero, feed, draw, payout, takeup):
        cx.release(tile)
    interval = fields['interval'] = cx.temp(2, 1)
    first = actual.rows(0, 1)
    shift = cx.binary('neg', first)
    cx.issue('copy_if', shift, first, fields['reverse'])
    start = fields['origin'] = cx.binary('add', fields['origin'], shift)
    cx.issue('copy', interval.rows(0, 1), start)
    cx.issue('neg', shift, span)
    distance = cx.select(fields['reverse'], shift, span)
    cx.issue('add', interval.rows(1, 1), start, distance)
    cx.release(shift)
    cx.release(distance)


def _project(cx, iterations):
    fields = cx.fields
    nodes = fields['position'].shape[0]
    lengths = _orient(cx, fields['segment_weight'])
    total = cx.binary('copy', lengths.rows(0, 1))
    for row in range(1, nodes - 1):
        cx.issue('add', total, total, lengths.rows(row, 1))
    inverse = emit_recip(cx, total, seed=cable_tension_limit._exact, steps=0)
    cx.issue('mul_rows', lengths, lengths, inverse)
    cx.issue('mul_rows', lengths, lengths, fields['deployed'])
    cx.release(inverse)
    cx.release(total)
    fields['reference_length'] = _orient(cx, lengths)

    initial = cx.binary('copy', fields['position'])
    mass = cx.binary('copy', fields['inv_mass'])
    for side, node in enumerate((0, nodes - 1)):
        weight = mass.rows(node, 1)
        cx.issue('fill', weight, weight, 0.)
        target = initial.rows(node, 1)
        for col in range(3):
            cx.issue('mul', target.cols(col), fields['endpoint_velocity'].rows(side, 1).cols(col), fields['dt'])
        cx.issue('add', target, target, fields['endpoint_position'].rows(side, 1))
    totals = cx.binary('add', mass.rows(0, nodes - 1), mass.rows(1, nodes - 1))
    mask = fields['no_response'] = cx.temp(nodes - 1, 1, nl.int32)
    cx.issue('le', mask, totals, 0.)
    cx.release(totals)
    cx.fields = dict(initial_position=_orient(cx, initial), initial_velocity=_orient(cx, fields['velocity']),
                     inv_mass=_orient(cx, mass), external_force=_orient(cx, fields['external_force']),
                     max_length=lengths, dt=fields['dt'])
    cx.release(initial)
    cx.release(mass)
    cable_tension_limit.emit(cx, [(row, row + 1) for row in range(nodes - 1)], iterations)
    projected, cx.fields = cx.fields, fields
    for name in ('position', 'velocity', 'reaction', 'tension'):
        fields[name] = _orient(cx, projected[name])
    for name, tile in projected.items():
        if name != 'dt':
            cx.release(tile)


def emit(cx, iterations):
    _allocate(cx)
    _project(cx, iterations)
    fields = cx.fields
    nodes = fields['position'].shape[0]
    work = fields['work'] = cx.binary('neg', fields['actual_change'])
    support = fields['support_work'] = cx.binary('fill', work, 0.)
    power = cx.temp(2, 3)
    for side, node in enumerate((0, nodes - 1)):
        speed = fields['endpoint_velocity'].rows(side, 1)
        cx.issue('copy', fields['velocity'].rows(node, 1), speed)
        load = fields['tension'].rows(0 if side == 0 else nodes - 2, 1)
        cx.issue('mul', work.rows(side, 1), work.rows(side, 1), load)
        cx.issue('mul', power.rows(side, 1), fields['reaction'].rows(node, 1), speed)
    for col in range(3):
        cx.issue('add', support, support, power.cols(col))
    cx.release(power)
    cx.issue('mul_rows', support, support, fields['dt'])


def build(nnode, iterations, G=1):
    if not isinstance(nnode, (int, np.integer)) or nnode < 2:
        raise ValueError('expected at least two nodes')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _conv.Context(G)
    vector, scalar = (int(nnode), 3), (1, 1)
    sizes = (vector, vector, scalar, scalar, scalar, (nnode, 1), (nnode - 1, 1), scalar,
             (2, 1), (2, 1), (2, 3), (2, 3), vector, scalar)
    for name, size in zip(_INPUTS, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'reverse' else nl.float32)
    emit(cx, iterations)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, velocity, origin, deployed, reverse, inv_mass, segment_weight, capacity, request, travel,
               endpoint_position, endpoint_velocity, external_force, dt):
        inputs = (position, velocity, origin, deployed, reverse, inv_mass, segment_weight, capacity, request, travel,
                  endpoint_position, endpoint_velocity, external_force, dt)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'reverse' else np.float32 for name in _INPUTS)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(sizes)], types, input_names=_INPUTS)


def _pack(state, inv_mass, segment_weight, capacity, request, travel, endpoint_position, endpoint_velocity,
          external_force, dt):
    position, velocity, origin, deployed, reverse = state
    if (position.ndim != 3 or position.shape[1] < 2 or position.shape[2] != 3 or velocity.shape != position.shape
            or position.dtype != np.float32 or velocity.dtype != np.float32):
        raise ValueError('expected matching float32 (nenv, nnode >= 2, 3) states')
    count, nodes = position.shape[:2]

    def field(value, *shape):
        array = np.broadcast_to(np.asarray(value, np.float32), (count, *shape))
        if not np.isfinite(array).all():
            raise ValueError('expected finite inputs')
        return array

    reverse = np.broadcast_to(reverse, (count,))
    dt = np.asarray(dt, np.float32)
    if reverse.dtype != np.bool_ or dt.ndim or not 0 < dt < np.inf:
        raise ValueError('expected boolean direction and positive finite scalar dt')
    mass, weights = field(inv_mass, nodes), field(segment_weight, nodes - 1)
    deployed, capacity, travel = field(deployed), field(capacity), field(travel, 2)
    if ((deployed < 0).any() or (deployed > capacity).any() or (travel < 0).any() or (mass < 0).any()
            or (weights < 0).any() or not (weights > 0).any(axis=1).all()):
        raise ValueError('invalid budget, stroke, mass or segment weights')
    pair = np.empty((count, 2), np.float32)
    return _Data(count, np.float32, field(position, nodes, 3), field(velocity, nodes, 3), field(origin), deployed,
                 reverse, mass, weights, capacity, field(request, 2), travel, field(endpoint_position, 2, 3),
                 field(endpoint_velocity, 2, 3), field(external_force, nodes, 3), field(dt), pair,
                 np.empty_like(deployed), np.empty_like(pair), np.empty_like(weights), np.empty_like(weights),
                 np.empty_like(position), np.empty_like(weights, dtype=bool), np.empty_like(pair), np.empty_like(pair))


def _result(data):
    return CableDualReel(State(*(getattr(data, name) for name in State._fields)),
                         *(getattr(data, name) for name in CableDualReel._fields[1:]))


def run(state, inv_mass, segment_weight, capacity, request, travel, endpoint_position, endpoint_velocity,
        external_force, dt, iterations):
    data = _pack(state, inv_mass, segment_weight, capacity, request, travel, endpoint_position, endpoint_velocity,
                 external_force, dt)
    return _result(build(data.position.shape[1], iterations).simulate(data))
