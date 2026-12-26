"""Shared-shaft dispatch with runtime convex loss tables and per-lane rejection."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('drive_loss_dispatch',
                  ('load', 'velocity', 'torque_knots', 'loss_knots', 'drive_efficiency', 'regen_efficiency',
                   'lower', 'upper', 'enabled'),
                  ('drive_torque', 'total_loss', 'delivered', 'unmet', 'invalid'))


def _inverse(cx, value):
    positive = cx.binary('greater', value, cx.binary('fill', value, 0.))
    return emit_recip_or(cx, value, positive, 1., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _columns(cx, value, width):
    result = cx.temp(value.shape[0], width)
    for index in range(width):
        cx.issue('copy', result.cols(index), value)
    return result


def _reduce(cx, op, value):
    result = cx.temp(value.shape[0], 1)
    cx.issue(op, result, value)
    return result


def _sum(cx, value):
    rows = _reduce(cx, 'sum_cols', value) if value.shape[1] > 1 else value
    total = cx.binary('copy', rows.rows(0, 1))
    for index in range(1, rows.shape[0]):
        cx.issue('add', total, total, rows.rows(index, 1))
    return total


def _clip(cx, value, low, high):
    result = cx.select(cx.binary('greater', low, value), low, value)
    cx.issue('copy_if', result, high, cx.binary('greater', result, high))
    return result


def _orient(cx, value, forward):
    width = value.shape[1]
    reverse = cx.temp(*value.shape)
    for index in range(width):
        cx.issue('copy', reverse.cols(index), value.cols(width - index - 1))
    cx.issue('copy_if', reverse, value, forward)
    return reverse


def _prefix(cx, cost, capacity, forward):
    """Accumulate capacity of strictly cheaper peers plus earlier ties, without sorting."""
    count, width = cost.shape
    keys = _orient(cx, cost, forward)
    amounts = _orient(cx, capacity, forward)
    before = cx.binary('fill', keys, 0.)
    ones = cx.binary('fill', keys, 1.)
    for drive in range(count):
        for index in range(width):
            peer = _columns(cx, keys.rows(drive, 1).cols(index), width)
            expanded = cx.binary('mul_rows', ones, peer)
            later = cx.binary('greater', keys, expanded)
            cheaper = cx.binary('greater', expanded, keys)
            inclusive = cx.binary('sub', ones, cheaper)
            if drive + 1 < count:
                tail = (drive + 1, count - drive - 1)
                cx.issue('copy', later.rows(*tail), inclusive.rows(*tail))
            if index + 1 < width:
                tail = (index + 1, width - index - 1)
                cx.issue('copy', later.rows(drive, 1).cols(*tail), inclusive.rows(drive, 1).cols(*tail))
            amount = _columns(cx, amounts.rows(drive, 1).cols(index), width)
            cx.issue('mul_rows', later, later, amount)
            cx.issue('add', before, before, later)
            for tile in (peer, expanded, later, cheaper, inclusive, amount):
                cx.release(tile)
    return _orient(cx, before, forward)


def emit(cx, fields):
    """Emit all segment decisions and recompute power from the committed torques."""
    op = cx.binary
    choose = cx.select
    fields = dict(fields)
    bad = op('fill', fields['load'], 0.)

    def reject(mask):
        cx.issue('add', bad, bad, _sum(cx, mask))

    for name in BINDING.reads[:-1]:
        value = fields[name]
        exponent = op('mask_bits', value, 0x7f800000)
        nonfinite = op('ge', exponent, 2.**127 * 1.5)
        reject(nonfinite)
        fields[name] = choose(op('le', nonfinite, 0.), value, 0.)
    knots, losses = fields['torque_knots'], fields['loss_knots']
    nknot = knots.shape[1]
    width = nknot - 1
    ones = op('fill', fields['lower'], 1.)
    speed = op('mul_rows', ones, fields['velocity'])
    enabled = op('ge', fields['enabled'], 1)
    low, high = fields['lower'], fields['upper']
    drive, regen = fields['drive_efficiency'], fields['regen_efficiency']
    zero = op('fill', ones, 0.)
    reject(op('greater', low, zero))
    reject(op('lt', high, 0.))
    reject(op('greater', knots.cols(0), low))
    reject(op('greater', high, knots.cols(width)))
    reject(op('lt', losses, 0.))
    reject(op('greater', _reduce(cx, 'min_cols', op('abs', knots)), zero))
    for efficiency in (drive, regen):
        reject(op('le', efficiency, 0.))
        reject(op('greater', efficiency, ones))

    start, stop = knots.cols(0, width), knots.cols(1, width)
    span = op('sub', stop, start)
    reject(op('le', span, 0.))
    inverse = _inverse(cx, span)
    rise = op('sub', losses.cols(1, width), losses.cols(0, width))
    slope = op('mul', rise, inverse)
    positive = op('ge', start, 0.)
    generation = _inverse(cx, regen)
    moving = op('greater', op('abs', speed), zero)
    pos_ratio = choose(moving, choose(op('lt', speed, 0.), generation, drive), 1.)
    neg_ratio = choose(moving, choose(op('lt', speed, 0.), drive, generation), 1.)
    ratio = choose(positive, _columns(cx, pos_ratio, width), _columns(cx, neg_ratio, width))
    unit = _columns(cx, ones, width)
    inv_ratio = _inverse(cx, ratio)
    transmission = op('mul', _columns(cx, speed, width), op('sub', unit, ratio))
    marginal = op('mul', op('add', slope, transmission), inv_ratio)
    if width > 1:
        for costs in (slope, marginal):
            reject(op('greater', costs.cols(0, width - 1), costs.cols(1, width - 1)))

    bounds = _clip(cx, knots, _columns(cx, choose(enabled, low, 0.), nknot),
                   _columns(cx, choose(enabled, high, 0.), nknot))
    left, right = bounds.cols(0, width), bounds.cols(1, width)
    neutral = choose(positive, left, right)
    minimum = choose(op('lt', marginal, 0.), right, choose(op('le', marginal, 0.), neutral, left))
    base = _sum(cx, op('mul', op('sub', minimum, neutral), ratio))
    delta = op('sub', fields['load'], base)
    demand = op('mul_rows', unit, _columns(cx, delta, width))
    forward = op('ge', demand, 0.)
    end = choose(forward, right, left)
    capacity = op('mul', op('abs', op('sub', end, minimum)), ratio)
    before = _prefix(cx, op('abs', marginal), capacity, forward)
    remaining = op('sub', op('abs', demand), before)
    step = op('mul', choose(op('ge', remaining, 0.), remaining, 0.), inv_ratio)
    partial = op('add', minimum, choose(forward, step, op('neg', step)))
    point = _clip(cx, choose(op('greater', capacity, remaining), partial, end), left, right)
    above = choose(op('greater', point, neutral), point, 0.)
    below = choose(op('greater', neutral, point), point, 0.)
    torque = op('sub', _reduce(cx, 'min_cols', below), _reduce(cx, 'min_cols', op('neg', above)))

    torque_table = _columns(cx, torque, width)
    from_left = op('sub', torque_table, start)
    to_right = op('sub', stop, torque_table)
    nearer = op('greater', from_left, to_right)
    anchor = choose(nearer, losses.cols(1, width), losses.cols(0, width))
    internal = op('add', anchor, op('mul', slope, choose(nearer, op('neg', to_right), from_left)))
    active = op('ge', from_left, 0.)
    if width > 1:
        cx.issue('mul', active.cols(0, width - 1), active.cols(0, width - 1),
                 op('greater', stop.cols(0, width - 1), torque_table.cols(0, width - 1)))
    factor = _reduce(cx, 'sum_cols', op('mul', active, ratio))
    delivered = _sum(cx, op('mul', torque, factor))
    friction = op('mul', op('mul', speed, torque), op('sub', ones, factor))
    power = op('add', _reduce(cx, 'sum_cols', op('mul', active, internal)), friction)
    loss = _sum(cx, choose(enabled, power, 0.))
    unmet = op('sub', fields['load'], delivered)
    valid = op('le', bad, 0.)
    invalid = cx.temp(1, 1, nl.int32)
    cx.issue('copy', invalid, op('ge', bad, 1.))
    return (choose(op('mul_rows', ones, valid), torque, 0.), choose(valid, loss, 0.),
            choose(valid, delivered, 0.), choose(valid, unmet, 0.), invalid)


def build(m=None, G=1, *, nu=None, nknot=None):
    if m is not None:
        drives = m.nu if nu is None else nu
        knots = m.nknot if nknot is None else nknot
        return m.cache((__name__, G, drives, knots), lambda: build(G=G, nu=drives, nknot=knots))
    if type(nu) is not int or nu < 1 or type(nknot) is not int or nknot < 2:
        raise ValueError('expected positive nu and at least two knots')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = 1 if name in ('load', 'velocity') else nu
        width = nknot if name.endswith('_knots') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'enabled' else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(load, velocity, torque_knots, loss_knots, drive_efficiency, regen_efficiency, lower, upper, enabled):
        inputs = (load, velocity, torque_knots, loss_knots, drive_efficiency, regen_efficiency, lower, upper, enabled)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name == 'enabled' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
