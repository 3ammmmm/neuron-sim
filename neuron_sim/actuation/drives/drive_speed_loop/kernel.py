"""Runtime-sampled speed control and winding update on resident drive tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

_STATE = ('remaining', 'integral', 'unlimited_current', 'current_request', 'current')
_INT = ('period', 'remaining', 'enabled', 'sampled')
BINDING = Binding(
    'drive_speed_loop',
    ('actuator_moment', 'qvel', 'target_velocity', 'timestep', 'period', 'enabled', 'kp', 'ki',
     'backcalc', 'integral_limit', 'speed_limit', 'resistance', 'inductance', 'torque_constant',
     'voltage_limit', 'current_limit', *_STATE),
    (*_STATE, 'sampled', 'actuator_velocity', 'voltage', 'actuator_force', 'qfrc_actuator'),
)


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _clip(cx, value, upper, lower=None):
    """Clamp an owned tile in place, symmetrically by default."""
    mask = cx.binary('greater', value, upper)
    cx.issue('copy_if', value, upper, mask)
    minimum = cx.binary('neg', upper) if lower is None else lower
    cx.issue('greater', mask, minimum, value)
    cx.issue('copy_if', value, minimum, mask)
    if lower is None:
        cx.release(minimum)
    cx.release(mask)
    return value


def _phase(cx, fields):
    previous = fields['remaining']
    sampled = cx.temp(*previous.shape, nl.int32)
    cx.issue('lt', sampled, previous, 1)
    cx.issue('mul', sampled, sampled, fields['enabled'])
    start = cx.temp(*previous.shape, nl.int32)
    cx.issue('fill', start, start, 1)
    cx.issue('copy_if', start, previous, fields['enabled'])
    cx.issue('copy_if', start, fields['period'], sampled)
    remaining = cx.temp(*previous.shape, nl.int32)
    one = cx.temp(*previous.shape, nl.int32)
    cx.issue('fill', one, one, 1)
    cx.ops.append(('decrement', remaining.ref(), start.ref(), one.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(one)
    cx.release(start)
    return remaining, sampled


def _request(cx, fields, raw, velocity, emf, inverse, sampled):
    rated = fields['current_limit']
    supply = fields['voltage_limit']
    fraction = emit_recip(cx, fields['speed_limit'], seed=_vector_recip, steps=0)
    speed = cx.binary('abs', velocity)
    cx.issue('mul', fraction, fraction, speed)
    cx.release(speed)
    cx.issue('neg', fraction, fraction)
    cx.issue('offset', fraction, fraction, 1.)
    positive = cx.binary('ge', fraction, 0.)
    capacity = cx.select(positive, fraction, 0.)
    cx.release(positive)
    cx.release(fraction)
    cx.issue('mul', capacity, capacity, rated)
    power = cx.binary('mul', raw, velocity)
    braking = cx.binary('le', power, 0.)
    cx.release(power)
    cx.issue('copy_if', capacity, rated, braking)
    cx.release(braking)
    bounded = _clip(cx, cx.binary('copy', raw), capacity)
    cx.release(capacity)
    lower = cx.binary('neg', supply)
    cx.issue('sub', lower, lower, emf)
    upper = cx.binary('sub', supply, emf)
    for bound in (lower, upper):
        cx.issue('mul', bound, bound, inverse)
    _clip(cx, bounded, upper, lower)
    cx.release(lower)
    cx.release(upper)
    _clip(cx, bounded, rated)
    request = cx.select(fields['enabled'], fields['current_request'], 0.)
    cx.issue('copy_if', request, bounded, sampled)
    cx.release(bounded)
    return request


def _winding(cx, fields, request, emf, inverse):
    resistance = fields['resistance']
    voltage = cx.binary('mul', resistance, request)
    cx.issue('add', voltage, voltage, emf)
    _clip(cx, voltage, fields['voltage_limit'])
    equilibrium = cx.binary('sub', voltage, emf)
    cx.issue('mul', equilibrium, equilibrium, inverse)
    static = cx.binary('le', fields['inductance'], 0.)
    dynamic = cx.binary('lt', static, 1.)
    inv_l = emit_recip_or(cx, fields['inductance'], dynamic, 0., seed=_vector_recip, steps=0)
    cx.release(dynamic)
    exponent = cx.binary('mul_rows', resistance, fields['timestep'])
    cx.issue('mul', exponent, exponent, inv_l)
    cx.release(inv_l)
    cx.issue('neg', exponent, exponent)
    decay = emit_exp(cx, exponent)
    change = cx.binary('offset', decay, -1.)
    small = cx.binary('ge', exponent, -.5)
    series = cx.binary('scale', exponent, 1 / 40320)
    for coefficient in (1 / 5040, 1 / 720, 1 / 120, 1 / 24, 1 / 6, .5, 1.):
        cx.issue('offset', series, series, coefficient)
        cx.issue('mul', series, series, exponent)
    cx.issue('copy_if', change, series, small)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    for tile in (small, series, exponent):
        cx.release(tile)
    current = cx.select(fields['enabled'], fields['current'], 0.)
    cx.issue('mul', current, current, decay)
    cx.release(decay)
    cx.issue('mul', change, change, equilibrium)
    cx.issue('sub', current, current, change)
    cx.release(change)
    cx.issue('copy_if', current, equilibrium, static)
    cx.release(static)
    cx.release(equilibrium)
    return voltage, _clip(cx, current, fields['current_limit'])


def emit(cx, fields):
    """Return new state and observations in binding order without modifying inputs."""
    remaining, sampled = _phase(cx, fields)
    moment = fields['actuator_moment']
    drives, dofs = moment.shape
    products = cx.binary('mul_rows', moment, fields['qvel'])
    velocity = cx.temp(drives, 1)
    cx.issue('sum_cols', velocity, products)
    cx.release(products)
    cx.issue('mul', velocity, velocity, fields['enabled'])
    error = cx.binary('sub', fields['target_velocity'], velocity)
    bias = _clip(cx, cx.binary('copy', fields['integral']), fields['integral_limit'])
    active = cx.binary('le', fields['ki'], 0.)
    cx.issue('lt', active, active, 1.)
    command = cx.binary('mul', fields['kp'], error)
    offset = cx.binary('mul', active, bias)
    cx.issue('add', command, command, offset)
    cx.release(offset)
    raw = cx.select(fields['enabled'], fields['unlimited_current'], 0.)
    cx.issue('copy_if', raw, command, sampled)
    cx.release(command)
    emf = cx.binary('mul', fields['torque_constant'], velocity)
    inverse = emit_recip(cx, fields['resistance'], seed=_vector_recip, steps=0)
    request = _request(cx, fields, raw, velocity, emf, inverse, sampled)
    voltage, current = _winding(cx, fields, request, emf, inverse)
    cx.release(inverse)
    cx.release(emf)
    rate = cx.binary('sub', current, raw)
    cx.issue('mul', rate, rate, fields['backcalc'])
    cx.issue('mul', error, error, fields['ki'])
    cx.issue('add', rate, rate, error)
    cx.release(error)
    duration = cx.binary('mul_rows', fields['period'], fields['timestep'])
    cx.issue('mul', rate, rate, duration)
    cx.release(duration)
    cx.issue('add', bias, bias, rate)
    cx.release(rate)
    _clip(cx, bias, fields['integral_limit'])
    integral = cx.select(fields['enabled'], fields['integral'], 0.)
    cx.issue('mul', active, active, sampled)
    cx.issue('copy_if', integral, bias, active)
    cx.release(active)
    cx.release(bias)
    force = cx.binary('mul', fields['torque_constant'], current)
    terms = cx.temp(drives, dofs)
    load = cx.temp(1, dofs)
    cx.ops.append(('weight_rows', terms.ref(), moment.ref(), force.ref()))
    cx.ops.append(('sum_rows', load.ref(), terms.ref(), None))
    cx.instructions['Vector'] += 2
    cx.release(terms)
    return remaining, integral, raw, request, current, sampled, velocity, voltage, force, load


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'decrement':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.subtract, engine=nisa.gpsimd_engine)
        elif op == 'weight_rows':
            moment = _conv._view(slots, left)
            force = _conv._view(slots, right).broadcast(3, moment.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=moment, data2=force,
                               op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'sum_rows':
            terms = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=terms, axis=(3,),
                               op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(m=None, G=1, *, nu=None, nv=None):
    """Specialize on drive and DOF counts. Period and phase are nonnegative int32 tiles."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if type(nu) is not int or type(nv) is not int or min(nu, nv) < 1:
        raise ValueError('expected positive nu and nv')
    cx = _conv.Context(G)
    sizes = {'actuator_moment': (nu, nv), 'qvel': (1, nv), 'timestep': (1, 1)}
    for name in BINDING.reads:
        dtype = nl.int32 if name in _INT else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(moment, qvel, target, timestep, period, enabled, kp, ki, backcalc, integral_limit,
               speed_limit, resistance, inductance, constant, supply, rated, remaining, integral,
               raw, request, current):
        inputs = (moment, qvel, target, timestep, period, enabled, kp, ki, backcalc, integral_limit,
                  speed_limit, resistance, inductance, constant, supply, rated, remaining, integral,
                  raw, request, current)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:count], dtypes)
