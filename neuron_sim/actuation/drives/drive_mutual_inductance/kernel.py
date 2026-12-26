"""Resident backward Euler solve for independent groups of coupled windings."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('drive_mutual_inductance',
                  ('actuator_moment', 'qvel', 'current', 'voltage', 'resistance', 'inductance', 'timestep',
                   'emf_constant', 'torque_constant', 'current_limit', 'enabled'),
                  ('actuator_velocity', 'back_emf', 'raw_current', 'current', 'actuator_force', 'copper_loss',
                   'qfrc_actuator', 'bad_env'))


def _expand(cx, source, rows, cols, transpose=False):
    """Materialize a transpose or singleton broadcast without crossing environments."""
    height, width = source.shape
    strides = (cx.shapes[source.slot][-1] if height > 1 else 0, int(width > 1))
    result = cx.temp(rows, cols)
    pattern = _chol._pattern(cx, source, rows, cols, *(strides[::-1] if transpose else strides))
    _chol._binary(cx, 'expand', result.ref(), pattern, None)
    return result


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'expand':
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        elif op in ('minimum', 'maximum'):
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.minimum if op == 'minimum' else nl.maximum,
                               engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _reduce(cx, op, source):
    result = cx.temp(source.shape[0], 1)
    cx.issue(op, result, source)
    return result


def _check(cx, good, values):
    row = _expand(cx, values, 1, values.shape[0], transpose=True)
    valid = _reduce(cx, 'min_cols', row)
    cx.issue('mul', good, good, valid)
    cx.release(row)
    cx.release(valid)


def _finite(cx, source):
    mask = cx.binary('abs', source)
    cx.issue('le', mask, mask, float(np.finfo(np.float32).max))
    return mask


def _validate(cx, good, block):
    """Check L before opening circuits or adding resistance, using Schur pivots."""
    size = block.shape[0]
    work = _expand(cx, block, size, size, transpose=True)
    cx.issue('sub', work, work, block)
    cx.issue('abs', work, work)
    cx.issue('le', work, work, 0.)
    symmetric = _reduce(cx, 'min_cols', work)
    _check(cx, good, symmetric)
    cx.release(symmetric)
    cx.issue('copy', work, block)
    for index in range(size):
        pivot = work.rows(index, 1).cols(index)
        valid = cx.binary('le', pivot, float(np.finfo(np.float32).max))
        positive = cx.binary('le', pivot, 0.)
        cx.issue('lt', positive, positive, 1.)
        cx.issue('mul', valid, valid, positive)
        cx.release(positive)
        cx.issue('mul', good, good, valid)
        length = size - index - 1
        if length:
            inverse = emit_recip_or(cx, pivot, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value),
                                    steps=0)
            edge = work.rows(index + 1, length).cols(index)
            multiplier = cx.binary('mul_rows', edge, inverse)
            delta = _expand(cx, multiplier, length, length)
            across = _expand(cx, edge, 1, length, transpose=True)
            cx.issue('mul_rows', delta, delta, across)
            tail = work.rows(index + 1, length).cols(index + 1, length)
            cx.issue('sub', tail, tail, delta)
            for tile in (inverse, multiplier, delta, across):
                cx.release(tile)
        cx.release(valid)
    cx.release(work)


def _solve(cx, good, block, active, old, resistance, dt, rhs):
    size = block.shape[0]
    finite = _finite(cx, block)
    rows = _reduce(cx, 'min_cols', finite)
    _check(cx, good, rows)
    clean = cx.select(finite, block, 0.)
    cx.release(rows)
    cx.release(finite)
    _validate(cx, good, clean)
    mask = _expand(cx, active, size, size)
    across = _expand(cx, active, 1, size, transpose=True)
    cx.issue('mul_rows', mask, mask, across)
    system = cx.select(mask, clean, 0.)
    cx.release(clean)
    cx.release(mask)
    cx.release(across)
    history = _expand(cx, old, 1, size, transpose=True)
    products = cx.binary('mul_rows', system, history)
    previous = _reduce(cx, 'sum_cols', products)
    cx.issue('add', rhs, previous, rhs)
    for tile in (history, products, previous):
        cx.release(tile)
    drop = cx.binary('mul_rows', resistance, dt)
    extra = cx.select(active, drop, 1.)
    for index in range(size):
        diagonal = system.rows(index, 1).cols(index)
        cx.issue('add', diagonal, diagonal, extra.rows(index, 1))
    cx.release(drop)
    cx.release(extra)
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, rhs)
    cx.issue('lt', failed, failed, 1.)
    cx.issue('mul', good, good, failed)
    for tile in (inverse, failed, system):
        cx.release(tile)


def emit(cx, groups, width):
    """Consume resident reads and rebind current to the committed next state."""
    fields = cx.fields
    moment, speed, current, voltage, resistance, matrix, dt, ke, kt, limit, enabled = (
        fields[name] for name in BINDING.reads)
    count, nv = moment.shape
    good = cx.temp(1, 1)
    cx.issue('fill', good, good, 1.)
    mask = _expand(cx, enabled, count, nv)
    arms = cx.select(mask, moment, 0.)
    cx.release(mask)
    terms = cx.binary('mul_rows', arms, speed)
    velocity = _reduce(cx, 'sum_cols', terms)
    cx.release(terms)
    emf = cx.select(enabled, ke, 0.)
    cx.issue('mul', emf, emf, velocity)
    old = cx.select(enabled, current, 0.)
    raw = cx.select(enabled, voltage, 0.)
    cx.issue('sub', raw, raw, emf)
    cx.issue('mul_rows', raw, raw, dt)
    for group in range(groups):
        _solve(cx, good, matrix.rows(group * width, width), enabled.rows(group * width, width),
               old.rows(group * width, width), resistance.rows(group * width, width), dt,
               raw.rows(group * width, width))
    finite = _finite(cx, raw)
    _check(cx, good, finite)
    cx.release(finite)
    zero_step = cx.binary('le', dt, 0.)
    freeze = _expand(cx, zero_step, count, 1)
    cx.issue('copy_if', raw, old, freeze)
    for tile in (zero_step, freeze, old):
        cx.release(tile)
    active = cx.binary('mul_rows', enabled, good)
    fields['actuator_velocity'] = cx.select(active, velocity, 0.)
    fields['back_emf'] = cx.select(active, emf, 0.)
    fields['raw_current'] = cx.select(active, raw, 0.)
    for tile in (velocity, emf, raw):
        cx.release(tile)
    lower = cx.binary('neg', limit)
    amps = cx.temp(count, 1)
    _chol._binary(cx, 'maximum', amps.ref(), fields['raw_current'].ref(), lower.ref())
    _chol._binary(cx, 'minimum', amps.ref(), amps.ref(), limit.ref())
    cx.release(lower)
    fields['current'] = amps
    force = cx.select(active, kt, 0.)
    cx.issue('mul', force, force, amps)
    fields['actuator_force'] = force
    loss = cx.binary('mul', amps, amps)
    cx.issue('mul', loss, loss, resistance)
    fields['copper_loss'] = loss
    weights = _expand(cx, force, count, nv)
    cx.issue('mul', weights, weights, arms)
    contributions = _expand(cx, weights, nv, count, transpose=True)
    total = _reduce(cx, 'sum_cols', contributions)
    valid = _expand(cx, good, nv, 1)
    fields['qfrc_actuator'] = cx.select(valid, total, 0.)
    fields['bad_env'] = cx.binary('lt', good, 1.)
    for tile in (active, arms, weights, contributions, total, valid, good):
        cx.release(tile)


def build(m=None, G=1, *, groups=1, width=2, nv=None):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, groups, width, size), lambda: build(G=G, groups=groups, width=width, nv=size))
    if any(type(dim) is not int or dim < 1 for dim in (groups, width, nv)):
        raise ValueError('expected positive groups, width and nv')
    cx = _conv.Context(G)
    count = groups * width
    special = {'actuator_moment': (count, nv), 'qvel': (1, nv), 'inductance': (count, width), 'timestep': (1, 1)}
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*special.get(name, (count, 1)))
    inputs = tuple(cx.shapes)
    emit(cx, groups, width)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(moment, speed, current, voltage, resistance, inductance, timestep, ke, kt, limit, enabled):
        args = (moment, speed, current, voltage, resistance, inductance, timestep, ke, kt, limit, enabled)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.int32 if index == outputs[-1] else nl.float32,
                             buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        inputs, (np.float32,) * (len(inputs) - 1) + (np.int32,))
