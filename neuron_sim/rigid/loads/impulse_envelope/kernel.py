"""Step-average world loads from runtime piecewise-linear impulse schedules."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'impulse_envelope',
    ('step_start', 'step_stop', 'start', 'stop', 'body_id', 'impulse', 'local_pos', 'knots',
     'heights', 'xpos', 'xquat', 'xipos', 'end', 'fraction', 'cancelled', 'missed', 'cancel', 'reset'),
    ('xfrc_applied', 'used', 'remaining', 'end', 'fraction', 'cancelled', 'missed'),
)


def _columns(cx, scalar, width):
    result = cx.temp(scalar.shape[0], width)
    for index in range(width):
        cx.issue('copy', result.cols(index), scalar)
    return result


def _maximum(cx, left, right):
    mask = cx.binary('greater', left, right)
    result = cx.select(mask, left, right)
    cx.release(mask)
    return result


def _offset(cx, point, left, width):
    delta = cx.binary('sub', point, left)
    negative = cx.binary('lt', delta, 0.)
    zero = cx.binary('fill', delta, 0.)
    cx.issue('copy_if', delta, zero, negative)
    beyond = cx.binary('greater', delta, width)
    cx.issue('copy_if', delta, width, beyond)
    for tile in (negative, zero, beyond):
        cx.release(tile)
    return delta


def _integral(cx, knots, heights, lower, upper):
    events, count = knots.shape
    segments = count - 1
    left = knots.cols(0, segments)
    width = cx.binary('sub', knots.cols(1, segments), left)
    first, last = heights.cols(0, segments), heights.cols(1, segments)
    total = cx.binary('add', first, last)
    cx.issue('scale', total, total, .5)
    cx.issue('mul', total, width, total)
    area = cx.temp(events, 1)
    cx.issue('sum_cols', area, total)
    cx.release(total)
    lower_cols = _columns(cx, lower, segments)
    begin = _offset(cx, lower_cols, left, width)
    cx.release(lower_cols)
    upper_cols = _columns(cx, upper, segments)
    end = _offset(cx, upper_cols, left, width)
    cx.release(upper_cols)
    center = cx.binary('add', begin, end)
    cx.issue('scale', center, center, .5)
    weight = emit_div(cx, center, width)
    mean = cx.binary('fill', weight, 1.)
    cx.issue('sub', mean, mean, weight)
    cx.issue('mul', mean, mean, first)
    cx.issue('mul', weight, weight, last)
    cx.issue('add', mean, mean, weight)
    cx.issue('sub', end, end, begin)
    cx.issue('mul', mean, mean, end)
    partial = cx.temp(events, 1)
    cx.issue('sum_cols', partial, mean)
    for tile in (width, begin, end, center, weight, mean):
        cx.release(tile)
    return emit_div(cx, partial, area)


def _loads(cx, fields, share):
    events = share.shape[0]
    bodies = fields['xpos'].shape[0]
    offset = cx.binary('sub', fields['xpos'], fields['xipos'])
    pose = _math._join(cx, offset, fields['xquat'])
    cx.release(offset)
    selected = cx.temp(events, 7)
    cx.issue('fill', selected, selected, 0.)
    zero = cx.binary('fill', share, 0.)
    active = cx.binary('greater', share, zero)
    cx.release(zero)
    masks = []
    for body in range(1, bodies):
        lower = cx.binary('ge', fields['body_id'], body)
        upper = cx.binary('le', fields['body_id'], body)
        cx.issue('mul', lower, lower, upper)
        cx.issue('mul', lower, lower, active)
        masks.append(lower)
        cx.release(upper)
        mask = _columns(cx, lower, 7)
        for event in range(events):
            cx.issue('copy_if', selected.rows(event, 1), pose.rows(body, 1), mask.rows(event, 1))
        cx.release(mask)
    cx.release(pose)
    cx.release(active)
    arm = _math.emit_rotate(cx, fields['local_pos'], selected.cols(3, 4))
    cx.issue('add', arm, selected.cols(0, 3), arm)
    dt = cx.binary('sub', fields['step_stop'], fields['step_start'])
    force = _math._scale(cx, share, fields['impulse'])
    cx.issue('mul_rows', force, force, _columns(cx, emit_recip(cx, dt), 3))
    wrench = _math._join(cx, force, _math.emit_cross(cx, arm, force))
    loads = cx.temp(bodies, 6)
    cx.issue('fill', loads, loads, 0.)
    for body, mask in enumerate(masks, 1):
        predicate = _columns(cx, mask, 6)
        terms = cx.select(predicate, wrench, 0.)
        cx.release(predicate)
        target = loads.rows(body, 1)
        for event in range(events):
            cx.issue('add', target, target, terms.rows(event, 1))
        cx.release(terms)
        cx.release(mask)
    return loads


def emit(cx, fields):
    start, stop = fields['start'], fields['stop']
    one = cx.binary('fill', start, 1.)

    def expand(value):
        return cx.binary('mul_rows', one, value)

    keep = cx.binary('lt', fields['reset'], 1)
    previous = cx.select(keep, fields['end'], -float('inf'))
    end = _maximum(cx, previous, fields['step_stop'])
    retain = expand(keep)
    fraction = cx.select(retain, fields['fraction'], 0.)
    cancelled = cx.binary('mul', retain, cx.binary('copy', fields['cancelled']))
    cancelled = _maximum(cx, cancelled, cx.binary('copy', fields['cancel']))
    missed = cx.binary('mul', retain, cx.binary('copy', fields['missed']))
    previous = expand(previous)
    step_start, step_stop = expand(fields['step_start']), expand(fields['step_stop'])
    gap = cx.binary('greater', step_start, _maximum(cx, previous, start))
    cx.issue('mul', gap, gap, cx.binary('greater', stop, previous))
    missed = _maximum(cx, missed, gap)
    duration = cx.binary('sub', stop, start)
    inverse = emit_recip(cx, duration)

    def normalized(time):
        value = _offset(cx, time, start, duration)
        cx.issue('mul', value, value, inverse)
        return cx.select(cx.binary('greater', stop, time), value, one)

    lower = normalized(_maximum(cx, previous, step_start))
    upper = normalized(step_stop)
    cx.issue('copy_if', lower, upper, cx.binary('greater', lower, upper))
    share = _integral(cx, fields['knots'], fields['heights'], lower, upper)
    valid = cx.binary('lt', cancelled, 1.)
    cx.issue('mul', valid, valid, cx.binary('ge', fields['body_id'], 1))
    cx.issue('mul', valid, valid, cx.binary('lt', fields['body_id'], fields['xpos'].shape[0]))
    cx.issue('mul', share, share, valid)
    cx.issue('add', fraction, fraction, share)
    cx.issue('copy_if', fraction, one, cx.binary('ge', fraction, 1.))
    complete = cx.binary('greater', stop, step_stop)
    cx.issue('add', complete, complete, missed)
    cx.issue('lt', complete, complete, 1.)
    cx.issue('mul', complete, complete, valid)
    cx.issue('copy_if', fraction, one, complete)
    used = _math._scale(cx, fraction, fields['impulse'])
    remaining = cx.binary('sub', fields['impulse'], used)
    loads = _loads(cx, fields, share)
    return loads, used, remaining, end, fraction, cancelled, missed


def build(m=None, G=1, *, nbody=None, nevent=None, nknot=None):
    if m is not None:
        sizes = (m.nbody, m.nevent if nevent is None else nevent, m.nknot if nknot is None else nknot)
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nbody=sizes[0], nevent=sizes[1], nknot=sizes[2]))
    if any(type(size) is not int or size < 1 for size in (nbody, nevent, nknot)) or nknot < 2:
        raise ValueError('expected positive body and event counts and at least two knots')
    cx = _conv.Context(G)
    dimensions = dict.fromkeys(('step_start', 'step_stop', 'end', 'reset'), (1, 1))
    dimensions.update(impulse=(nevent, 3), local_pos=(nevent, 3), knots=(nevent, nknot),
                      heights=(nevent, nknot), xpos=(nbody, 3), xquat=(nbody, 4), xipos=(nbody, 3))
    integers = ('body_id', 'cancelled', 'missed', 'cancel', 'reset')
    for name in BINDING.reads:
        dtype = nl.int32 if name in integers else nl.float32
        cx.fields[name] = cx.temp(*dimensions.get(name, (nevent, 1)), dtype=dtype)
    outputs = []
    for name, tile in zip(BINDING.writes, emit(cx, cx.fields), strict=True):
        if name in integers:
            bits = cx.temp(*tile.shape, dtype=nl.int32)
            cx.issue('copy', bits, tile)
            tile = bits
        outputs.append(tile.slot)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    outputs = tuple(outputs)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(step_start, step_stop, start, stop, body_id, impulse, local_pos, knots, heights,
               xpos, xquat, xipos, end, fraction, cancelled, missed, cancel, reset):
        inputs = (step_start, step_stop, start, stop, body_id, impulse, local_pos, knots, heights,
                  xpos, xquat, xipos, end, fraction, cancelled, missed, cancel, reset)
        tiles = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        _conv.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
