"""Runtime motor spectra and transmission work on resident environment tiles."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_trig import emit_sincos
from neuron_sim.types import Binding

BINDING = Binding('drive_torque_ripple', (
    'actuator_moment', 'qvel', 'mechanical_angle', 'current', 'base_torque', 'pole_pairs', 'initial_phase',
    'orders', 'cogging_amplitude', 'cogging_phase', 'current_amplitude', 'current_phase', 'timestep', 'valid',
), (
    'electrical_angle', 'cogging_torque', 'current_ripple', 'actuator_force', 'actuator_velocity',
    'qfrc_actuator', 'shaft_power', 'mechanical_work',
))
TorqueRippleResult = namedtuple('TorqueRippleResult', BINDING.writes)


def _spectrum(cx, argument, amplitude, phase):
    shifted = cx.binary('add', argument, phase)
    sine, cosine = emit_sincos(cx, shifted)
    _release(cx, shifted, cosine)
    cx.issue('mul', sine, sine, amplitude)
    total = cx.temp(sine.shape[0], 1)
    cx.issue('sum_cols', total, sine)
    cx.release(sine)
    return total


def emit(cx):
    fields = cx.fields
    valid = fields['valid']
    angle = cx.select(valid, fields['mechanical_angle'], 0.)
    poles = cx.binary('copy', fields['pole_pairs'])
    cx.issue('mul', angle, angle, poles)
    cx.release(poles)
    phase = cx.select(valid, fields['initial_phase'], 0.)
    cx.issue('add', angle, angle, phase)
    cx.release(phase)
    force = cx.select(valid, fields['base_torque'], 0.)
    if 'orders' in fields:
        argument = cx.binary('copy', fields['orders'])
        for column in range(argument.shape[1]):
            term = argument.cols(column)
            cx.issue('mul', term, term, angle)
        total = _spectrum(cx, argument, fields['cogging_amplitude'], fields['cogging_phase'])
        cogging = cx.select(valid, total, 0.)
        cx.release(total)
        ripple = _spectrum(cx, argument, fields['current_amplitude'], fields['current_phase'])
        cx.release(argument)
        current = cx.select(valid, fields['current'], 0.)
        cx.issue('mul', ripple, ripple, current)
        cx.release(current)
        cx.issue('add', force, force, cogging)
        cx.issue('add', force, force, ripple)
    else:
        cogging = cx.binary('fill', angle, 0.)
        ripple = cx.binary('fill', angle, 0.)

    source = fields['actuator_moment']
    nu, nv = source.shape
    moment = cx.binary('fill', source, 0.)
    for column in range(nv):
        cx.issue('copy_if', moment.cols(column), source.cols(column), valid)
    terms = cx.binary('mul_rows', moment, fields['qvel'])
    velocity = cx.temp(nu, 1)
    cx.issue('sum_cols', velocity, terms)
    cx.release(terms)
    for column in range(nv):
        component = moment.cols(column)
        cx.issue('mul', component, component, force)
    load = cx.binary('copy', moment.rows(0, 1))
    for motor in range(1, nu):
        cx.issue('add', load, load, moment.rows(motor, 1))
    cx.release(moment)
    power = cx.binary('mul', force, velocity)
    work = cx.binary('mul_rows', power, fields['timestep'])
    return angle, cogging, ripple, force, velocity, load, power, work


def build(m=None, G=1, *, nu=None, nv=None, nh=None):
    if m is not None:
        nu = m.nu if nu is None else nu
        nv = m.nv if nv is None else nv
        nh = m.nh if nh is None else nh
        return m.cache((__name__, G, nu, nv, nh), lambda: build(G=G, nu=nu, nv=nv, nh=nh))
    if any(type(size) is not int for size in (nu, nv, nh)) or min(nu, nv) < 1 or nh < 0:
        raise ValueError('expected positive nu, nv and nonnegative nh')
    cx = Context(G)
    reads = BINDING.reads if nh else BINDING.reads[:7] + BINDING.reads[-2:]
    sizes = {'actuator_moment': (nu, nv), 'qvel': (1, nv), 'timestep': (1, 1)}
    sizes.update(dict.fromkeys(BINDING.reads[7:12], (nu, nh)))
    integers = ('pole_pairs', 'orders', 'valid')
    for name in reads:
        dtype = nl.int32 if name in integers else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(reads) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(inputs)):
            nisa.dma_copy(dst=slots[idx], src=inputs[idx])
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            results.append(out)
        return tuple(results)

    @nki.jit
    def kernel(moment, speed, angle, current, base, poles, phase, orders, cog_amp, cog_phase, amp, offset, step, valid):
        return launch((moment, speed, angle, current, base, poles, phase, orders, cog_amp, cog_phase, amp, offset,
                       step, valid))

    @nki.jit
    def empty(moment, speed, angle, current, base, poles, phase, step, valid):
        return launch((moment, speed, angle, current, base, poles, phase, step, valid))

    types = tuple(np.int32 if name in integers else np.float32 for name in reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel if nh else empty, shapes[:len(reads)], types, input_names=reads)


def run(actuator_moment, qvel, mechanical_angle, current, base_torque, pole_pairs, initial_phase,
        orders, cogging_amplitude, cogging_phase, current_amplitude, current_phase, timestep, valid=True, *, G=1):
    """Simulate the float32 array interface, broadcasting shared inputs without evaluating them."""
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    states = mechanical_angle, current, base_torque
    tables = cogging_amplitude, cogging_phase, current_amplitude, current_phase
    if any(field.dtype != np.float32 for field in (actuator_moment, qvel, *states, *tables)):
        raise ValueError('expected float32 inputs')
    if qvel.shape != (nenv, nv) or any(field.shape != shape for field in states):
        raise ValueError('inconsistent motor state or velocity shape')
    if pole_pairs.shape != (nu,) or orders.ndim != 2 or orders.shape[0] != nu:
        raise ValueError('expected (nu,) pole pairs and (nu, nh) orders')
    for field in (pole_pairs, orders):
        if field.dtype.kind not in 'iu' or any(not 0 < int(value) < 2**31 for value in field.flat):
            raise ValueError('expected positive int32 pole pairs and orders')
    if any(field.shape != orders.shape or not np.isfinite(field).all() for field in tables):
        raise ValueError('expected finite harmonic tables matching orders')
    phase = np.broadcast_to(np.asarray(initial_phase, np.float32), shape)
    step = np.asarray(timestep, np.float32)
    valid = np.broadcast_to(valid, shape)
    if step.ndim or not np.isfinite(step) or step < 0 or not np.isfinite(phase).all() or valid.dtype != np.bool_:
        raise ValueError('expected finite phase, nonnegative scalar timestep and boolean valid')
    shared = [np.broadcast_to(field, (nenv, *field.shape)) for field in (orders, *tables)]
    values = (actuator_moment, qvel, *states, np.broadcast_to(pole_pairs, shape), phase, *shared,
              np.broadcast_to(step, (nenv,)), valid)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, values, strict=True)))
    program = build(G=G, nu=nu, nv=nv, nh=orders.shape[1])
    result = TorqueRippleResult(*(np.empty(qvel.shape if name == 'qfrc_actuator' else shape, np.float32)
                                  for name in BINDING.writes))
    width = 128 * G
    for batch, args in enumerate(program.batches(data)):
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, -1)[:len(chunk)]
    return result
