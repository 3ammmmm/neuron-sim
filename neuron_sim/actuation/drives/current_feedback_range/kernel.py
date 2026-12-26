"""Bipolar current feedback with separate incoming and committed history tiles."""

from math import factorial
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class CurrentFeedbackResult(NamedTuple):
    wide: np.ndarray
    code: np.ndarray
    saturated: np.ndarray
    measured: np.ndarray
    voltage: np.ndarray
    limited: np.ndarray
    integral: np.ndarray
    current: np.ndarray
    valid: np.ndarray


BINDING = Binding('current_feedback_range', ('current', 'wide', 'integral', 'target', 'back_emf', 'settings'),
                  CurrentFeedbackResult._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_ROWS = 15


def bind(current, wide, integral, target, back_emf, timestep, *, thresholds, zero, gain, max_code,
         kp, ki, voltage_limit, resistance, inductance):
    if current.ndim != 2 or current.dtype != np.float32:
        raise ValueError('expected a float32 current frame')
    nenv, motors = current.shape
    if wide.dtype != np.bool_ or wide.shape != current.shape or any(
            field.shape != current.shape or field.dtype != np.float32 for field in (integral, target, back_emf)):
        raise ValueError('inconsistent feedback frames')
    dt = np.asarray(timestep, np.float32)
    vectors = kp, ki, voltage_limit, resistance, inductance
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('invalid timestep')
    if thresholds.shape != (motors, 2) or gain.shape != (motors, 2, 2) or any(
            field.shape != (motors,) for field in vectors):
        raise ValueError('inconsistent motor settings')
    if any(field.dtype != np.float32 or not np.isfinite(field).all() or (field < 0).any()
           for field in (*vectors, thresholds, gain)) or (gain == 0).any() or (resistance == 0).any() or (
            thresholds[:, 0] >= thresholds[:, 1]).any():
        raise ValueError('invalid motor settings')
    if (zero.shape != (motors, 2) or max_code.shape != (motors,) or zero.dtype.kind not in 'iu'
            or max_code.dtype.kind not in 'iu' or (max_code > 2**23).any() or (zero <= 0).any()
            or (zero >= max_code[:, None]).any()):
        raise ValueError('invalid ADC settings')
    rows = (*thresholds.T, *zero.T, *gain.reshape(motors, 4).T, max_code, *vectors, np.broadcast_to(dt, (motors,)))
    settings = np.broadcast_to(np.stack(rows, dtype=np.float32), (nenv, _ROWS, motors))
    return _Data(nenv, np.float32, current, wide, integral, target, back_emf, settings,
                 np.empty_like(current, np.int64), np.empty_like(wide), np.empty_like(current),
                 np.empty_like(current), np.empty_like(wide), np.empty(nenv, bool))


def _decay(cx, exponent):
    """Evaluate exp and expm1 without subtracting nearly equal numbers for short steps."""
    small = cx.binary('ge', exponent, -.5)
    arg = cx.select(small, exponent, 0.)
    series = cx.binary('fill', arg, 1. / factorial(9))
    for degree in range(8, 0, -1):
        cx.issue('mul', series, series, arg)
        cx.issue('offset', series, series, 1. / factorial(degree))
    cx.issue('mul', series, series, arg)
    cx.release(arg)
    decay = emit_exp(cx, exponent)
    delta = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', delta, series, small)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    cx.release(series)
    cx.release(small)
    return decay, delta


def emit(cx):
    """Emit one sample and return fresh output tiles, leaving the read bank intact."""
    fields = cx.fields
    scratch = []

    def op(kind, left, right=None):
        value = cx.binary(kind, left, right)
        scratch.append(value)
        return value

    def select(mask, yes, no):
        value = cx.select(mask, yes, no)
        scratch.append(value)
        return value

    def release_except(*live):
        for tile in scratch:
            if tile not in live:
                cx.release(tile)
        scratch.clear()

    current, wide, integral, target, emf, settings = (fields[name] for name in BINDING.reads)
    low, high, narrow, broad, neg, pos, wide_neg, wide_pos, last, kp, ki, limit, resistance, inductance, dt = (
        settings.rows(index, 1) for index in range(_ROWS))

    def integer(value):
        result = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', result, value)
        return result

    def finite(value):
        bits = cx.binary('mask_bits', value, 0x7f800000)
        cx.issue('lt', bits, bits, float('inf'))
        return bits

    good = finite(current)
    held_current = cx.select(good, current, 0.)
    good_integral = finite(integral)
    held_integral = cx.select(good_integral, integral, 0.)
    cx.issue('mul', good, good, good_integral)
    cx.release(good_integral)

    def check(value):
        mask = finite(value)
        cx.issue('mul', good, good, mask)
        cx.release(mask)

    check(target)
    check(emf)
    magnitude = op('abs', held_current)
    stay = op('greater', magnitude, low)
    enter = op('lt', op('greater', high, magnitude), 1.)
    selected = select(wide, stay, enter)
    origin = select(selected, broad, narrow)
    positive = op('ge', held_current, 0.)
    slope = select(selected, select(positive, wide_pos, wide_neg), select(positive, pos, neg))
    release_except(selected, origin, slope)

    raw = op('add', origin, op('mul', slope, held_current))
    check(raw)
    below = op('lt', raw, 0.)
    above = op('greater', raw, last)
    saturated = op('add', below, above)
    sample = select(above, last, raw)
    cx.issue('copy_if', sample, op('fill', raw, 0.), below)
    nearest = integer(sample)
    rounded = op('copy', nearest)
    cx.release(nearest)
    tie_down = op('ge', op('sub', sample, rounded), .5)
    code = op('add', rounded, tie_down)
    measured = emit_div(cx, op('sub', code, origin), slope)
    check(measured)
    release_except(saturated, code)
    cx.release(origin)
    cx.release(slope)

    error = op('sub', target, measured)
    check(error)
    demand = op('add', op('mul', kp, error), held_integral)
    check(demand)
    lower = op('neg', limit)
    upper_clip = op('greater', demand, limit)
    lower_clip = op('greater', lower, demand)
    limited = op('add', upper_clip, lower_clip)
    voltage = select(upper_clip, limit, demand)
    cx.issue('copy_if', voltage, lower, lower_clip)
    zero = op('fill', error, 0.)
    block = select(upper_clip, op('greater', error, zero), op('mul', lower_clip, op('le', error, 0.)))
    drive = select(block, zero, error)
    updated = op('add', held_integral, op('mul', op('mul', dt, ki), drive))
    check(updated)
    release_except(limited, voltage, updated)

    steady = emit_div(cx, op('sub', voltage, emf), resistance)
    check(steady)
    dynamic = op('greater', inductance, op('fill', inductance, 0.))
    exponent = emit_div(cx, op('mul', op('neg', dt), resistance), select(dynamic, inductance, 1.))
    decay, delta = _decay(cx, exponent)
    transient = op('sub', op('mul', held_current, decay), op('mul', steady, delta))
    advanced = select(dynamic, transient, steady)
    check(advanced)
    release_except(advanced)
    for tile in (exponent, decay, delta, steady):
        cx.release(tile)

    valid = cx.temp(1, 1)
    cx.issue('min_cols', valid, good)
    commit = cx.temp(*current.shape)
    cx.ops.append(('expand', commit.ref(), valid.ref(), current.shape[1]))
    cx.instructions['Vector'] += 1
    outputs = (integer(select(commit, selected, wide)), integer(select(commit, code, -1.)),
               integer(op('mul', commit, saturated)), cx.select(commit, measured, 0.), cx.select(commit, voltage, 0.),
               integer(op('mul', commit, limited)), cx.select(commit, updated, held_integral),
               cx.select(commit, advanced, held_current), integer(valid))
    release_except()
    for tile in (commit, valid, good, held_current, held_integral, selected, code, saturated, measured,
                 voltage, limited, updated, advanced):
        cx.release(tile)
    return outputs


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, width = instruction
        if kind == 'expand':
            mask = _conv._view(slots, source)
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=mask.broadcast(3, width), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: build(m.nu, G))
    if m < 1:
        raise ValueError('expected a positive motor count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(_ROWS if name == 'settings' else 1, m, nl.int32 if name == 'wide' else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def feedback(current, wide, integral, target, back_emf, settings):
        inputs = current, wide, integral, target, back_emf, settings
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        out = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=out[index], src=slots[outputs[index]])
        return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8]

    dtypes = tuple(np.int32 if name == 'wide' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        feedback, shapes[:count], dtypes)


def run(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(data.current.shape[1]).simulate(data)
    return CurrentFeedbackResult(*(getattr(result, name) for name in BINDING.writes))
