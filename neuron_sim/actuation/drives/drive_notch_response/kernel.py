"""Runtime notch design, request history and implicit series-elastic response."""

import math

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'drive_notch_response',
    ('rotor_velocity', 'deflection', 'qvel', 'ctrl', 'qfrc_applied', 'load_invweight', 'timestep',
     'gear', 'rotor_inertia', 'stiffness', 'damping', 'ctrlrange', 'center_hz', 'bandwidth_hz',
     'history', 'enabled', 'reset'),
    ('rotor_velocity', 'deflection', 'qvel', 'motor_torque', 'actuator_force', 'qfrc_actuator',
     'filtered_ctrl', 'history', 'coeff'),
)


def _pack(cx, *columns):
    result = cx.temp(columns[0].shape[0], len(columns))
    for index, column in enumerate(columns):
        cx.issue('copy', result.cols(index), column)
    return result


def _coefficients(cx, fields):
    """Nyquist bounds keep all three sine arguments within [-pi/2, pi/2]."""
    width = cx.binary('mul', fields['bandwidth_hz'], fields['timestep'])
    cx.issue('scale', width, width, math.pi)
    total = cx.binary('sin', width)
    cx.issue('scale', width, width, -1.)
    cx.issue('offset', width, width, math.pi / 2)
    cx.issue('sin', width, width)
    cx.issue('add', total, total, width)
    gain = emit_recip(cx, total)
    cx.issue('mul', gain, gain, width)
    cx.release(total)
    cx.release(width)
    middle = cx.binary('mul', fields['center_hz'], fields['timestep'])
    cx.issue('scale', middle, middle, -math.tau)
    cx.issue('offset', middle, middle, math.pi / 2)
    cx.issue('sin', middle, middle)
    cx.issue('mul', middle, middle, gain)
    cx.issue('scale', middle, middle, -2.)
    last = cx.binary('scale', gain, 2.)
    cx.issue('offset', last, last, -1.)
    return gain, middle, last


def _notch(cx, fields, zero):
    gain, middle, last = _coefficients(cx, fields)
    coeff = _pack(cx, gain, middle, gain, middle, last)
    ctrl = fields['ctrl']
    samples = [cx.select(fields['reset'], zero, fields['history'].cols(index)) for index in range(4)]
    filtered = cx.binary('mul', ctrl, gain)
    for sample, weight, op in zip(samples, (middle, gain, middle, last), ('add', 'add', 'sub', 'sub'), strict=True):
        term = cx.binary('mul', sample, weight)
        cx.issue(op, filtered, filtered, term)
        cx.release(term)
    request = cx.select(fields['enabled'], filtered, ctrl)
    history = _pack(cx, ctrl, samples[0], request, samples[2])
    for tile in (*samples, filtered, gain, middle, last):
        cx.release(tile)
    return request, history, coeff


def emit(cx, fields):
    """Consume resident inputs without overwriting the previous frame."""
    zero = cx.binary('fill', fields['ctrl'], 0.)
    request, history, coeff = _notch(cx, fields, zero)
    lower, upper = fields['ctrlrange'].cols(0), fields['ctrlrange'].cols(1)
    mask = cx.binary('greater', lower, request)
    motor = cx.select(mask, lower, request)
    cx.issue('greater', mask, motor, upper)
    cx.issue('copy_if', motor, upper, mask)
    cx.release(mask)

    rotor, stretch, load = (cx.select(fields['reset'], zero, fields[name])
                            for name in ('rotor_velocity', 'deflection', 'qvel'))
    cx.release(zero)
    step, gear, stiffness = fields['timestep'], fields['gear'], fields['stiffness']
    rotor_step = emit_div(cx, step, fields['rotor_inertia'])
    load_step = cx.binary('mul', step, fields['load_invweight'])
    work = cx.binary('mul', rotor_step, motor)
    cx.issue('add', rotor, rotor, work)
    cx.issue('mul', work, load_step, fields['qfrc_applied'])
    cx.issue('add', load, load, work)
    feedback = cx.binary('mul', step, stiffness)
    cx.issue('add', feedback, feedback, fields['damping'])
    response = cx.binary('mul', gear, gear)
    cx.issue('mul', response, response, load_step)
    cx.issue('add', response, response, rotor_step)
    cx.issue('mul', response, response, feedback)
    cx.issue('offset', response, response, 1.)
    force = emit_recip(cx, response)
    cx.release(response)
    cx.issue('mul', work, gear, load)
    cx.issue('sub', work, rotor, work)
    cx.issue('mul', work, feedback, work)
    cx.issue('mul', feedback, stiffness, stretch)
    cx.issue('add', work, feedback, work)
    cx.release(feedback)
    cx.issue('mul', force, force, work)
    transmitted = cx.binary('mul', gear, force)
    cx.issue('mul', work, rotor_step, force)
    cx.issue('sub', rotor, rotor, work)
    cx.release(rotor_step)
    cx.issue('mul', work, load_step, transmitted)
    cx.issue('add', load, load, work)
    cx.release(load_step)
    cx.issue('mul', work, gear, load)
    cx.issue('sub', work, rotor, work)
    cx.issue('mul', work, step, work)
    cx.issue('add', stretch, stretch, work)
    cx.release(work)
    return rotor, stretch, load, motor, force, transmitted, request, history, coeff


def build(m=None, G=1, *, nu=None):
    """Specialize on axis count; broadcast scalar and axis inputs before batching."""
    if m is not None:
        axes = m.nu if nu is None else nu
        return m.cache((__name__, G, axes), lambda: build(G=G, nu=axes))
    if type(nu) is not int or nu < 1:
        raise ValueError('expected positive nu')
    cx = _conv.Context(G)
    widths = {'ctrlrange': 2, 'history': 4}
    for name in BINDING.reads:
        dtype = nl.int32 if name in ('enabled', 'reset') else nl.float32
        cx.fields[name] = cx.temp(nu, widths.get(name, 1), dtype)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep, gear,
               rotor_inertia, stiffness, damping, ctrlrange, center_hz, bandwidth_hz, history, enabled, reset):
        inputs = (rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep, gear,
                  rotor_inertia, stiffness, damping, ctrlrange, center_hz, bandwidth_hz, history, enabled, reset)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
