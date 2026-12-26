"""Runtime DC winding terminals, one-way freewheel and gross energy accounting."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

BINDING = Binding('motor_power_off', (
    'actuator_moment', 'qvel', 'voltage', 'previous', 'timestep', 'resistance', 'inductance',
    'torque_constant', 'bus_voltage', 'enabled', 'terminal_mode'), (
    'actuator_velocity', 'current', 'actuator_force', 'qfrc_actuator', 'mechanical_work',
    'copper_loss', 'supplied_energy', 'returned_energy', 'history'))
_INTEGER = ('enabled', 'terminal_mode')


def _extra(cx, kind, source, shape):
    result = cx.temp(*shape)
    cx.ops.append((kind, result.ref(), source.ref(), None))
    cx.instructions['GpSimd' if kind == 'log' else 'Vector'] += 1
    return result


def _release_scratch(cx, owned, *keep):
    saved = owned | {tile.slot for tile in keep}
    for index, shape in enumerate(cx.shapes):
        if index not in saved and index not in cx.free:
            cx.release(_conv.Tile(index, 0, shape[2], 0, shape[3]))


def _poly(cx, value, coefficients):
    result = cx.binary('fill', value, coefficients[0])
    for coefficient in coefficients[1:]:
        cx.issue('mul', result, result, value)
        cx.issue('offset', result, result, coefficient)
    return result


def _zero_decay(cx, ratio):
    """log(1+r); near zero use 2 atanh(r/(2+r)) to retain small ratios."""
    op = cx.binary
    argument = op('offset', ratio, 1.)
    logarithm = _extra(cx, 'log', argument, ratio.shape)
    small = op('le', ratio, 2.)
    reduced = cx.select(small, ratio, 0.)
    tangent = emit_div(cx, reduced, op('offset', reduced, 2.))
    series = _poly(cx, op('mul', tangent), tuple(2 / degree for degree in range(21, 0, -2)))
    return cx.select(small, op('mul', tangent, series), logarithm)


def _factor(cx, decay):
    square = cx.binary('mul', decay)
    return _poly(cx, square, (1/47900160, -1/1209600, 1/30240, -1/720, 1/12))


def _response(cx, initial, steady, decay, opened, cutoff):
    """Integrate both moments, using endpoint series where 1-exp(-x) cancels."""
    op = cx.binary
    small = op('le', decay, 1.)
    short = cx.select(small, decay, 0.)
    series = _poly(cx, short, (1/39916800, -1/3628800, 1/362880, -1/40320, 1/5040, -1/720,
                               1/120, -1/24, 1/6, -0.5, 1.))
    tail = emit_exp(cx, op('neg', decay))
    rise = cx.select(small, op('mul', short, series), op('offset', op('neg', tail), 1.))
    remaining = cx.select(small, op('offset', op('neg', rise), 1.), tail)
    end = op('add', op('mul', initial, remaining), op('mul', steady, rise))
    reversed_sign = op('lt', op('mul', initial, end), 0.)
    zero = op('mul', opened, op('add', cutoff, reversed_sign))
    end = cx.select(op('le', zero, 0.), end, 0.)
    change = op('sub', end, initial)
    series_factor = _factor(cx, short)
    midpoint = op('scale', op('add', initial, end), 0.5)
    short_mean = op('add', midpoint, op('mul', op('mul', change, short), series_factor))
    inverse = emit_recip(cx, cx.select(small, op('fill', decay, 1.), decay))
    weight = op('mul', rise, inverse)
    long_mean = op('add', op('mul', initial, weight), op('mul', steady, op('offset', op('neg', weight), 1.)))
    reciprocal_rise = emit_recip(cx, cx.select(small, op('fill', rise, 1.), rise))
    long_factor = op('mul', inverse, op('sub', op('offset', reciprocal_rise, -0.5), inverse))
    variance = op('mul', op('mul', change), cx.select(small, series_factor, long_factor))
    return end, cx.select(small, short_mean, long_mean), variance


def _prefix(cx, start, steady, decay):
    """Mean up to first zero: integral of the ODE gives steady + start/decay."""
    op = cx.binary
    small = op('lt', decay, 0.5)
    short = cx.select(small, decay, 0.)
    weight = op('offset', op('neg', op('mul', short, _factor(cx, short))), 0.5)
    safe = cx.select(small, op('fill', decay, 1.), decay)
    return cx.select(small, op('mul', start, weight), op('add', steady, emit_div(cx, start, safe)))


def _sanitize(cx, fields):
    op = cx.binary
    valid = op('fill', fields['timestep'], 1.)
    safe = {}
    for name, tile in fields.items():
        if name in _INTEGER:
            mask = op('mul', op('ge', tile, 0), op('le', tile, 1))
        else:
            mask = op('le', op('abs', tile), float(np.finfo(np.float32).max))
            if name in ('resistance', 'inductance', 'bus_voltage', 'timestep'):
                lower = op('greater', tile, op('fill', tile, 0.)) if name == 'resistance' else op('ge', tile, 0.)
                cx.issue('mul', mask, mask, lower)
            safe[name] = cx.select(mask, tile, 1. if name == 'resistance' else 0.)
        if mask.shape != (1, 1):
            mask = _extra(cx, 'all_valid', mask, (1, 1))
        cx.issue('mul', valid, valid, mask)
    return safe, valid


def emit(cx, fields):
    """Consume resident frame inputs and return independent result and history tiles."""
    op = cx.binary
    owned = set(range(len(cx.shapes))) - cx.free
    enabled = op('ge', fields['enabled'], 1)
    opened = op('mul', op('lt', enabled, 1.), op('lt', fields['terminal_mode'], 1))
    fields, valid = _sanitize(cx, dict(fields, voltage=cx.select(enabled, fields['voltage'], 0.)))
    _release_scratch(cx, owned, enabled, opened, valid, *fields.values())
    moment, speed = fields['actuator_moment'], fields['qvel']
    start, bus, command = fields['previous'], fields['bus_voltage'], fields['voltage']
    ones = op('fill', start, 1.)
    good = op('mul_rows', ones, valid)
    step = op('mul_rows', ones, fields['timestep'])
    resistance, inductance = fields['resistance'], fields['inductance']
    dynamic = op('greater', inductance, op('fill', start, 0.))
    tau = cx.select(dynamic, emit_div(cx, inductance, resistance), 1.)
    velocity = cx.temp(moment.shape[0], 1)
    cx.issue('sum_cols', velocity, op('mul_rows', moment, speed))
    emf = op('mul', velocity, fields['torque_constant'])
    negative_bus = op('neg', bus)
    clipped = cx.select(op('greater', command, bus), bus, command)
    clipped = cx.select(op('greater', negative_bus, clipped), negative_bus, clipped)
    clamp = cx.select(op('lt', start, 0.), bus, negative_bus)
    applied = cx.select(opened, clamp, clipped)
    steady = emit_div(cx, op('sub', applied, emf), resistance)
    crossing = op('mul', dynamic, op('lt', op('mul', start, steady), 0.))
    ratio = emit_div(cx, cx.select(crossing, op('neg', start), 0.), cx.select(crossing, steady, 1.))
    zero_time = op('mul', tau, _zero_decay(cx, ratio))
    reaches = op('mul', crossing, op('le', op('sub', zero_time, step), 0.))
    conducting = op('mul', dynamic, op('greater', op('abs', start), op('fill', start, 0.)))
    isolated = op('mul', opened, op('lt', conducting, 1.))
    duration = cx.select(op('mul', opened, reaches), zero_time, step)
    duration = cx.select(op('lt', isolated, 1.), duration, 0.)
    decay = emit_div(cx, cx.select(dynamic, duration, 0.), tau)
    initial = cx.select(dynamic, start, steady)
    cutoff = op('add', isolated, reaches)
    _release_scratch(cx, owned, valid, good, moment, speed, start, step, resistance, dynamic, tau, velocity,
                     emf, applied, steady, initial, decay, opened, cutoff, duration, enabled, reaches, zero_time,
                     fields['torque_constant'])
    end, mean, variance = _response(cx, initial, steady, decay, opened, cutoff)
    end = cx.select(dynamic, end, cx.select(opened, op('fill', start, 0.), steady))
    charge = op('mul', duration, mean)
    loss = op('mul', op('mul', resistance, duration), op('add', op('mul', mean), variance))
    moving = op('greater', step, op('fill', step, 0.))
    average = cx.select(moving, emit_div(cx, charge, cx.select(moving, step, 1.)), end)
    force = op('mul', fields['torque_constant'], average)
    terms = op('mul', moment, _extra(cx, 'expand_cols', force, moment.shape))
    load = op('fill', speed, 0.)
    for motor in range(moment.shape[0]):
        cx.issue('add', load, load, terms.rows(motor, 1))
    prefix = cx.select(op('mul', enabled, reaches), zero_time, 0.)
    before = _prefix(cx, start, steady, emit_div(cx, prefix, tau))
    first = op('mul', applied, op('mul', before, prefix))
    last = op('sub', op('mul', applied, charge), first)
    supplied = op('add', cx.select(op('ge', first, 0.), first, 0.), cx.select(op('ge', last, 0.), last, 0.))
    returned = op('add', cx.select(op('lt', first, 0.), op('neg', first), 0.),
                  cx.select(op('lt', last, 0.), op('neg', last), 0.))
    work = op('mul', emf, charge)
    load_mask = _extra(cx, 'expand_cols', valid, speed.shape)
    outputs = tuple(cx.select(load_mask if tile is load else good, tile, 0.)
                    for tile in (velocity, end, force, load, work, loss, supplied, returned, end))
    _release_scratch(cx, owned, *outputs)
    return outputs


def _execute(slots, ops):
    for operation in ops:
        if operation[0] == 'log':
            nisa.activation(dst=_conv._view(slots, operation[1]), data=_conv._view(slots, operation[2]),
                            op=nl.log, engine=nisa.engine.gpsimd)
        elif operation[0] == 'all_valid':
            nisa.tensor_reduce(dst=_conv._view(slots, operation[1]), data=_conv._view(slots, operation[2]),
                               op=nl.min, axis=(2, 3), engine=nisa.vector_engine)
        elif operation[0] == 'expand_cols':
            dst = _conv._view(slots, operation[1])
            source = _conv._view(slots, operation[2])
            nisa.tensor_copy(dst=dst, src=source.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (operation,))


def build(m=None, G=1, *, nu=None, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if type(nu) is not int or type(nv) is not int or min(nu, nv) < 1:
        raise ValueError('expected positive nu and nv')
    cx = _conv.Context(G)
    sizes = {'actuator_moment': (nu, nv), 'qvel': (1, nv), 'timestep': (1, 1)}
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype=nl.int32 if name in _INTEGER else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(moment, speed, voltage, previous, timestep, resistance, inductance, constant, bus, enabled, mode):
        inputs = (moment, speed, voltage, previous, timestep, resistance, inductance, constant, bus, enabled, mode)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
