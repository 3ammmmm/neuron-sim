"""Material-rank projection and nodal reaction on a frozen cable."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.supports.cable_sliding_mass.kernel import _clip, _geometry, _locate, _scale, _weight
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cable.supports.cable_slider_train.static import BINDING
from neuron_sim.types import make_data_class

CableSliderTrain = NamedTuple('CableSliderTrain', [(name, np.ndarray) for name in BINDING.writes])
_INPUTS = tuple(name for name in BINDING.reads if name != 'iterations')
_Data = make_data_class(dict.fromkeys(_INPUTS + BINDING.writes))


def _row(tile, index):
    return tile.rows(index, 1)


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _rank(cx, start, active, ids):
    """Count predecessors, breaking equal-coordinate ties on the integer ID."""
    size = start.shape[0]
    high, low = (cx.temp(size, 1, nl.int32) for _ in range(2))
    cx.issue('mask_bits', high, ids, 0x7fff0000)
    cx.issue('mask_bits', low, ids, 0xffff)
    rank = cx.binary('fill', start, 0.)
    count = cx.binary('fill', _row(start, 0), 0.)
    for index in range(size):
        present = _row(active, index)
        cx.issue('add', count, count, present)
        for other in range(index):
            delta = cx.binary('sub', _row(start, index), _row(start, other))
            upper = cx.binary('sub', _row(high, index), _row(high, other))
            later = cx.binary('greater', _row(low, index), _row(low, other))
            cx.issue('copy_if', later, cx.binary('ge', upper, 0.), cx.binary('abs', upper))
            cx.issue('copy_if', later, cx.binary('ge', delta, 0.), cx.binary('abs', delta))
            both = cx.binary('mul', present, _row(active, other))
            cx.issue('mul', later, later, both)
            cx.issue('add', _row(rank, index), _row(rank, index), later)
            cx.issue('sub', both, both, later)
            cx.issue('add', _row(rank, other), _row(rank, other), both)
    masks = []
    remaining = active
    for index in range(size):
        higher = cx.binary('ge', rank, index + 1.)
        masks.append(cx.binary('sub', remaining, higher))
        remaining = higher
    return masks, count


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _gather(cx, masks, source):
    result = cx.binary('fill', source, 0.)
    for index, mask in enumerate(masks):
        for slot in range(len(masks)):
            cx.issue('copy_if', _row(result, index), _row(source, slot), _row(mask, slot))
    return result


def _scatter(cx, masks, source):
    result = cx.binary('fill', source, 0.)
    for index, mask in enumerate(masks):
        term = cx.binary('mul_rows', mask, _row(source, index))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _infeasible(cx, start, pinned, count, total, gap):
    op = cx.binary
    origin = op('fill', count, 0.)
    previous = op('fill', count, 0.)
    bad = op('fill', count, 0.)
    for index in range(start.shape[0] + 1):
        if index == start.shape[0]:
            rank, bound = op('offset', count, -1.), total
            check = op('ge', count, 1.)
        else:
            rank, bound = op('fill', count, float(index)), _row(start, index)
            check = _row(pinned, index)
        required = op('mul', gap, op('sub', rank, previous))
        short = op('greater', required, op('sub', bound, origin))
        cx.issue('copy_if', bad, check, op('mul', short, check))
        cx.issue('copy_if', origin, bound, check)
        cx.issue('copy_if', previous, rank, check)
    return bad


def _project(cx, predicted, weight, count, gap, total, iterations):
    op = cx.binary
    size = weight.shape[0]
    arc = op('copy', predicted)
    multiplier = op('fill', arc, 0.)
    zero = op('fill', arc, 0.)
    if size > 1:
        inverse = op('add', weight.rows(0, size - 1), weight.rows(1, size - 1))
        usable = op('greater', inverse, zero.rows(0, size - 1))
        for index in range(size - 1):
            mask = _row(usable, index)
            cx.issue('mul', mask, mask, op('ge', count, index + 2.))
        effective = emit_recip_or(cx, inverse, usable, 0., seed=_seed, steps=0)
    for _ in range(iterations):
        for index in range(size - 1):
            left, right = _row(arc, index), _row(arc, index + 1)
            accumulated = _row(multiplier, index)
            separation = op('sub', right, left)
            deficit = op('sub', gap, separation)
            change = op('mul', deficit, _row(effective, index))
            lower = op('neg', accumulated)
            clamp = op('greater', lower, change)
            cx.issue('copy_if', change, lower, clamp)
            cx.issue('add', accumulated, accumulated, change)
            for target, slot, sign in ((left, index, 'sub'), (right, index + 1, 'add')):
                shift = op('mul', change, _row(weight, slot))
                cx.issue(sign, target, target, shift)
                cx.release(shift)
            for temp in (separation, deficit, change, lower, clamp):
                cx.release(temp)
        clipped = _clip(cx, arc, total, zero)
        cx.release(arc)
        arc = clipped
    return arc, multiplier


def _errors(cx, arc, count, gap):
    worst = cx.binary('fill', count, 0.)
    inverted = cx.binary('fill', count, 0.)
    for index in range(1, arc.shape[0]):
        diff = cx.binary('sub', _row(arc, index), _row(arc, index - 1))
        present = cx.binary('ge', count, index + 1.)
        short = cx.binary('sub', gap, diff)
        cx.issue('mul', short, short, present)
        cx.issue('copy_if', worst, short, cx.binary('greater', short, worst))
        cx.issue('copy_if', inverted, present, cx.binary('mul', present, cx.binary('lt', diff, 0.)))
    return worst, inverted


def _solve(cx, start, predicted, weight, pinned, active, total, iterations):
    fields, op = cx.fields, cx.binary
    masks, count = _rank(cx, start, active, fields['slider_id'])
    gap = fields['min_spacing']
    ordered, trial, inverse, locks = (_gather(cx, masks, tile) for tile in (start, predicted, weight, pinned))
    bad = _infeasible(cx, ordered, locks, count, _row(total, 0), gap)
    projected, multiplier = _project(cx, trial, inverse, count, gap, total, iterations)
    error, inverted = _errors(cx, projected, count, gap)
    original, _ = _errors(cx, ordered, count, gap)
    usable = op('mul', op('lt', bad, 1.), op('greater', _row(total, 0), op('fill', count, 0.)))
    rejected = op('mul', usable, inverted)
    accept = op('sub', usable, rejected)
    fields.update(active_count=_integer(cx, count), infeasible=_integer(cx, bad),
                  order_rejected=_integer(cx, rejected), spacing_error=cx.select(accept, error, original))
    exchange = op('mul_rows', active, accept)
    return cx.select(exchange, _scatter(cx, masks, projected), start), _scatter(cx, masks, multiplier), exchange


def _weights(cx, masks, fraction, one):
    complement = cx.binary('sub', one, fraction)
    return [_weight(cx, masks, index, fraction, complement) for index in range(len(masks) + 1)]


def _interpolate(cx, nodes, weights):
    result = cx.temp(weights[0].shape[0], 3)
    cx.issue('fill', result, result, 0.)
    for index, weight in enumerate(weights):
        for axis in range(3):
            term = cx.binary('mul_rows', weight, _row(nodes, index).cols(axis))
            cx.issue('add', result.cols(axis), result.cols(axis), term)
            cx.release(term)
    return result


def _world(cx, transport, weights, tangent, speed):
    return cx.binary('add', _interpolate(cx, transport, weights), _scale(cx, tangent, speed))


def _masked(cx, vector, mask):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def emit(cx, iterations):
    fields, op = cx.fields, cx.binary
    resident = set(range(len(cx.shapes))) - cx.free
    nodes = fields['node_position']
    one = op('fill', fields['arc_length'], 1.)
    zero = op('fill', one, 0.)
    active = op('ge', fields['slider_id'], 0)
    free = op('lt', fields['fixed'], 1)
    dt = op('mul_rows', one, fields['dt'])
    mass = cx.select(active, fields['mass'], 1.)
    force = _masked(cx, fields['external_force'], active)
    transport = _masked(cx, fields['node_velocity'], op('lt', fields['node_fixed'], 1))
    edges, total = _geometry(cx, nodes, one)
    start = _clip(cx, cx.select(active, fields['arc_length'], zero), total, zero)
    _, local, tangent, entry, collapsed = _locate(cx, edges, start, total, one, zero)
    valid = op('mul', active, op('sub', one, collapsed))
    initial = cx.select(op('mul', valid, free), fields['relative_speed'], zero)
    incoming = _world(cx, transport, _weights(cx, entry, local, one), tangent, initial)
    external = op('mul', dt, emit_dot3(cx, force, tangent))
    weight = op('mul', free, emit_recip(cx, mass, seed=_seed, steps=0))
    trial = op('add', initial, op('mul', external, weight))
    predicted = op('add', start, op('mul', dt, trial))
    end, multiplier, exchange = _solve(cx, start, predicted, weight, op('sub', one, free), active,
                                       total, iterations)
    inverse_dt = emit_recip(cx, dt, seed=_seed, steps=0)
    recovered = op('mul', op('sub', end, start), inverse_dt)
    changed = op('abs', op('sub', end, predicted))
    speed = cx.select(changed, recovered, trial)
    first = op('le', end, 0.)
    last = op('le', op('sub', total, end), 0.)
    cx.issue('copy_if', speed, zero, op('mul', first, op('lt', speed, 0.)))
    cx.issue('copy_if', speed, zero, op('mul', last, op('greater', speed, zero)))
    speed = cx.select(exchange, speed, initial)
    segment, fraction, direction, exit_masks, _ = _locate(cx, edges, end, total, one, zero)
    cx.issue('copy_if', segment, _integer(cx, op('fill', one, -1.)), op('sub', one, valid))
    weights = _weights(cx, exit_masks, fraction, one)
    outgoing = _world(cx, transport, weights, direction, speed)
    load = op('sub', _scale(cx, force, dt), _scale(cx, op('sub', outgoing, incoming), mass))
    load = _masked(cx, load, exchange)
    impulse = op('fill', nodes, 0.)
    for index, factor in enumerate(weights):
        reaction = _scale(cx, load, factor)
        node = _row(impulse, index)
        for slot in range(one.shape[0]):
            cx.issue('add', node, node, _row(reaction, slot))
        cx.release(reaction)
    cx.issue('add', weights[-1], weights[-1], collapsed)
    constraint = op('sub', op('mul', mass, op('sub', speed, initial)), external)
    fields.update(arc_length=end, relative_speed=speed, segment=segment, fraction=op('mul', valid, fraction),
                  position=_masked(cx, _interpolate(cx, nodes, weights), active), velocity=_masked(cx, outgoing, valid),
                  pair_impulse=cx.select(exchange, op('mul', multiplier, inverse_dt), zero),
                  constraint_impulse=cx.select(exchange, constraint, zero), node_impulse=impulse,
                  at_endpoint=_integer(cx, op('mul', valid, op('add', first, last))))
    resident.update(tile.slot for tile in fields.values())
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def build(nnode, nslider, iterations, G=1):
    if type(nnode) is not int or nnode < 2 or type(nslider) is not int or nslider < 1:
        raise ValueError('expected at least two nodes and one slider slot')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    cx = _conv.Context(G)
    types = []
    for name in _INPUTS:
        rows = nnode if name.startswith('node_') else (1 if name in ('min_spacing', 'dt') else nslider)
        width = 3 if name in ('node_position', 'node_velocity', 'external_force') else 1
        integer = name in ('slider_id', 'fixed', 'node_fixed')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, int(iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(_INPUTS) + len(outputs)

    @nki.jit
    def kernel(position, velocity, ids, arc, speed, mass, gap, dt, fixed, node_fixed, force):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, velocity, ids, arc, speed, mass, gap, dt, fixed, node_fixed, force)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(_INPUTS)], tuple(types), input_names=_INPUTS)


def _pack(node_position, node_velocity, slider_id, arc_length, relative_speed, mass, min_spacing,
          dt, iterations, fixed=False, node_fixed=False, external_force=0):
    nodes = node_position
    if (nodes.ndim != 3 or nodes.shape[-1] != 3 or nodes.shape[1] < 2 or nodes.shape != node_velocity.shape
            or nodes.dtype != np.float32 or node_velocity.dtype != np.float32):
        raise ValueError('expected matching float32 (nenv, nnode, 3) states')
    ids = np.asarray(slider_id)
    if (ids.ndim != 2 or len(ids) != len(nodes) or ids.dtype.kind != 'i' or np.any(ids < -1)
            or np.any(ids > np.iinfo(np.int32).max)):
        raise ValueError('expected signed (nenv, nslider) IDs in int32 range >= -1')
    fixed, node_fixed = np.broadcast_to(fixed, ids.shape), np.broadcast_to(node_fixed, nodes.shape[:2])
    if fixed.dtype != bool or node_fixed.dtype != bool:
        raise ValueError('expected boolean fixed masks')
    gap, step = (np.broadcast_to(np.asarray(value, np.float32), (len(nodes),)) for value in (min_spacing, dt))
    arc, speed, mass = (np.broadcast_to(np.asarray(value, np.float32), ids.shape)
                        for value in (arc_length, relative_speed, mass))
    force = np.broadcast_to(np.asarray(external_force, np.float32), (*ids.shape, 3))
    active = ids >= 0
    if (not all(np.isfinite(value).all() for value in (nodes, node_velocity, gap, step)) or np.any(gap < 0)
            or np.any(step <= 0) or np.any(mass[active] <= 0)
            or not all(np.isfinite(value[active]).all() for value in (arc, speed, mass, force))):
        raise ValueError('invalid cable state, spacing, time step or active mass')
    for row in ids:
        keys = row[row >= 0]
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate slider identity')
    return _Data(len(nodes), nodes.dtype, nodes, node_velocity, ids, arc, speed, mass, gap, step, fixed,
                 node_fixed, force, segment=np.empty(ids.shape, np.int32), fraction=np.empty_like(arc),
                 position=np.empty_like(force), velocity=np.empty_like(force), pair_impulse=np.empty_like(arc),
                 constraint_impulse=np.empty_like(arc), node_impulse=np.zeros_like(nodes),
                 at_endpoint=np.empty(ids.shape, bool), active_count=np.zeros(len(nodes), np.int32),
                 infeasible=np.zeros(len(nodes), bool), order_rejected=np.zeros(len(nodes), bool),
                 spacing_error=np.zeros(len(nodes), np.float32))


def run(node_position, node_velocity, slider_id, arc_length, relative_speed, mass, min_spacing,
        dt, iterations, fixed=False, node_fixed=False, external_force=0) -> CableSliderTrain:
    data = _pack(node_position, node_velocity, slider_id, arc_length, relative_speed, mass, min_spacing,
                 dt, iterations, fixed, node_fixed, external_force)
    if data.slider_id.size:
        data = build(node_position.shape[1], data.slider_id.shape[1], iterations).simulate(data)
    return CableSliderTrain(*(getattr(data, name) for name in BINDING.writes))
