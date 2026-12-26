"""Batched second-order drives with runtime coefficients and dense moment rows."""

from math import factorial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp, emit_sincos
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'actuator_second_order',
    ('act', 'act_dot', 'ctrl', 'timestep', 'omega', 'damping', 'actrange', 'gain', 'bias',
     'actuator_moment', 'enabled', 'reset'),
    ('act', 'act_dot', 'actuator_force', 'qfrc_actuator'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


def _decay(cx, value, *, difference=False):
    """Compute exp(-x) or 1-exp(-x), retaining small real-pole separations."""
    negative = cx.binary('neg', value)
    exponential = emit_exp(cx, negative)
    small = cx.binary('le', value, 1.)
    cx.issue('fill', negative, negative, 1.)
    if difference:
        cx.issue('sub', exponential, negative, exponential)
    argument = cx.select(small, value, 0.)
    series = cx.binary('fill', value, 1 / factorial(11))
    for degree in range(10, 0, -1):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, (-1)**(degree + 1) / factorial(degree))
    cx.issue('mul', series, series, argument)
    if not difference:
        cx.issue('sub', series, negative, series)
    cx.release(negative)
    cx.issue('copy_if', exponential, series, small)
    for tile in (argument, series, small):
        cx.release(tile)
    return exponential


def _transition(cx, omega, damping, dt):
    decay = cx.binary('mul', omega, damping)
    exponent = cx.binary('mul', decay, dt)
    cosine = _decay(cx, exponent)
    cx.release(exponent)
    sine = cx.binary('mul', dt, cosine)
    square = cx.binary('mul', damping, damping)
    cx.issue('offset', square, square, -1.)
    magnitude = cx.binary('abs', square)
    cx.release(square)
    critical = cx.binary('le', magnitude, 0.)
    one = cx.binary('fill', omega, 1.)
    cx.issue('copy_if', magnitude, one, critical)
    cx.release(critical)
    root = emit_rsqrt(cx, magnitude)
    cx.issue('mul', root, root, magnitude)
    cx.release(magnitude)
    freq = cx.binary('mul', omega, root)
    angle = cx.binary('mul', freq, dt)
    oscillation, wave = emit_sincos(cx, angle)
    cx.release(angle)
    cx.issue('mul', oscillation, oscillation, cosine)
    cx.issue('mul', wave, wave, cosine)
    under_sine = emit_div(cx, oscillation, freq)
    under = cx.binary('lt', damping, 1.)
    cx.issue('copy_if', cosine, wave, under)
    cx.issue('copy_if', sine, under_sine, under)
    for tile in (oscillation, wave, under_sine, under):
        cx.release(tile)

    over = cx.binary('greater', damping, one)
    cx.release(one)
    cx.issue('add', root, root, damping)
    duration = cx.binary('mul', omega, dt)
    exponent = emit_div(cx, duration, root)
    cx.release(duration)
    cx.release(root)
    slow = _decay(cx, exponent)
    cx.release(exponent)
    cx.issue('scale', freq, freq, 2.)
    separation = cx.binary('mul', freq, dt)
    difference = _decay(cx, separation, difference=True)
    cx.release(separation)
    cx.issue('mul', difference, difference, slow)
    over_sine = emit_div(cx, difference, freq)
    cx.issue('scale', difference, difference, 0.5)
    cx.issue('sub', slow, slow, difference)
    cx.issue('copy_if', cosine, slow, over)
    cx.issue('copy_if', sine, over_sine, over)
    for tile in (freq, difference, over_sine, slow, over):
        cx.release(tile)
    cx.issue('mul', decay, decay, sine)
    return cosine, sine, decay


def _clip(cx, value, lower, upper):
    mask = cx.binary('greater', value, upper)
    cx.issue('copy_if', value, upper, mask)
    cx.issue('greater', mask, lower, value)
    cx.issue('copy_if', value, lower, mask)
    cx.release(mask)


def emit(cx, model, constants):
    """Update both state slots in place, then commit force through current moment rows."""
    act, speed, ctrl, dt, omega, damping, limits, gain, bias, moment, enabled, reset = (
        cx.fields[name] for name in BINDING.reads)
    force, total = (cx.fields[name] for name in BINDING.writes[2:])
    lower, upper = limits.cols(0), limits.cols(1)
    cosine, sine, drag = _transition(cx, omega, damping, dt)
    zero = cx.binary('fill', act, 0.)
    start = cx.binary('copy', zero)
    _clip(cx, start, lower, upper)
    cx.issue('copy_if', act, start, reset)
    cx.issue('copy_if', speed, zero, reset)
    cx.release(start)
    target = cx.select(enabled, ctrl, act)
    offset = cx.binary('sub', act, target)
    position = cx.binary('add', cosine, drag)
    cx.issue('mul', position, position, offset)
    cx.issue('add', position, target, position)
    cx.release(target)
    velocity = cx.binary('mul', sine, speed)
    cx.issue('add', position, position, velocity)
    mask = cx.binary('le', dt, 0.)
    cx.issue('copy_if', position, act, mask)
    cx.issue('sub', cosine, cosine, drag)
    cx.issue('mul', cosine, cosine, speed)
    cx.issue('mul', velocity, omega, omega)
    cx.issue('mul', velocity, velocity, sine)
    cx.issue('mul', velocity, velocity, offset)
    cx.issue('sub', velocity, cosine, velocity)
    for tile in (cosine, sine, drag, offset):
        cx.release(tile)
    for left, right, direction in ((upper, position, 'le'), (position, lower, 'ge')):
        cx.issue('greater', mask, left, right)
        inward = cx.binary(direction, velocity, 0.)
        cx.issue('add', mask, mask, inward)
        cx.release(inward)
        cx.issue('le', mask, mask, 0.)
        cx.issue('copy_if', velocity, zero, mask)
    _clip(cx, position, lower, upper)
    cx.issue('copy_if', act, position, enabled)
    cx.issue('copy_if', speed, velocity, enabled)
    for tile in (mask, position, zero, velocity):
        cx.release(tile)
    raw = cx.binary('mul', gain, act)
    cx.issue('add', raw, raw, bias)
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, raw, enabled)
    cx.release(raw)
    for axis in range(moment.shape[1]):
        terms = cx.select(enabled, moment.cols(axis), 0.)
        cx.issue('mul', terms, terms, force)
        column = total.cols(axis)
        cx.issue('copy', column, terms.rows(0, 1))
        for drive in range(1, moment.shape[0]):
            cx.issue('add', column, column, terms.rows(drive, 1))
        cx.release(terms)


def build(m=None, G=1, *, nu=None, nv=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if not nu or not nv or min(nu, nv) < 1:
        raise ValueError('expected positive nu and nv')
    cx = _conv.Context(G)
    sizes = {'actrange': (nu, 2), 'actuator_moment': (nu, nv), 'qfrc_actuator': (1, nv)}
    for name in BINDING.reads + BINDING.writes[2:]:
        dtype = nl.int32 if name in ('enabled', 'reset') else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype=dtype)
    emit(cx, m, ())
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(act, act_dot, ctrl, timestep, omega, damping, actrange, gain, bias, actuator_moment, enabled, reset):
        inputs = (act, act_dot, ctrl, timestep, omega, damping, actrange, gain, bias, actuator_moment, enabled, reset)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 10 + (np.int32,) * 2)


def bind(act, act_dot, ctrl, timestep, omega, damping, actrange, gain, bias, actuator_moment,
         *, enabled=True, reset=False):
    """Pack inputs without precomputing any transition coefficients."""
    nenv, nu = act.shape
    nv = actuator_moment.shape[2]
    for value, shape in ((act, act.shape), (act_dot, act.shape), (ctrl, act.shape), (actrange, (nu, 2)),
                         (actuator_moment, (nenv, nu, nv))):
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError(f'expected float32 {shape}')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative timestep')
    for param in (omega, damping, gain, bias):
        if param.shape != (nu,) or param.dtype != np.float32 or not np.isfinite(param).all():
            raise ValueError('expected finite float32 drive parameters')
    if (omega <= 0).any() or (damping < 0).any():
        raise ValueError('invalid frequency or damping')
    if not np.isfinite(actrange).all() or (actrange[:, 0] > actrange[:, 1]).any():
        raise ValueError('invalid actrange')
    enabled = np.broadcast_to(enabled, act.shape)
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    return _Data(nenv, np.float32, act, act_dot, ctrl, np.broadcast_to(dt, act.shape),
                 np.broadcast_to(omega, act.shape), np.broadcast_to(damping, act.shape),
                 np.broadcast_to(actrange, (nenv, nu, 2)), np.broadcast_to(gain, act.shape),
                 np.broadcast_to(bias, act.shape), actuator_moment, enabled, np.broadcast_to(reset, act.shape),
                 np.empty_like(act), np.empty((nenv, nv), np.float32))
