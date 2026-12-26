"""One implicit series-elastic force step, with a static rotor-to-load map."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'pd_elastic_force',
    ('inertia', 'initial_qvel', 'qfrc_applied', 'initial_rotor_velocity', 'initial_deflection',
     'gear', 'rotor_inertia', 'stiffness', 'damping', 'target_force', 'kp', 'kd', 'timestep',
     'torque_min', 'torque_max', 'integral', 'ki', 'backcalc', 'integral_min', 'integral_max'),
    ('measured_force', 'unlimited_torque', 'motor_torque', 'saturated', 'rotor_velocity',
     'deflection', 'qvel', 'actuator_force', 'load_force', 'qfrc_actuator', 'next_integral'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
ElasticForceResult = namedtuple('ElasticForceResult', BINDING.writes)


def _shape(name, nv, nu):
    if name == 'inertia':
        return nv, nv
    if name == 'timestep':
        return 1, 1
    if name in ('initial_qvel', 'qfrc_applied', 'qvel', 'qfrc_actuator'):
        return nv, 1
    return nu, 1


def emit(cx, axis, constants=()):
    """Eliminate rotors twice; only the first solve includes controller gains."""
    fields = cx.fields
    (mass, velocity, applied, initial, stretch, gear, inertia, stiffness, damping, goal, kp, kd,
     dt, lower, upper, history, ki, backcalc, minimum, maximum) = (fields[key] for key in BINDING.reads)
    (measured, request, motor, saturated, rotor, deflection, load, force, transmitted, total,
     updated) = (fields[key] for key in BINDING.writes)
    binary = cx.binary

    def clip(value, low, high, dst, mask=None):
        below = binary('greater', low, value)
        above = binary('greater', value, high)
        cx.issue('copy', dst, value)
        cx.issue('copy_if', dst, low, below)
        cx.issue('copy_if', dst, high, above)
        if mask is not None:
            cx.issue('add', mask, below, above)
        cx.release(below)
        cx.release(above)

    def timed(value):
        return binary('mul_rows', value, dt)

    def project(value):
        mapped = _conv.gather_static(cx, value, axis)
        cx.issue('mul', mapped, mapped, gear)
        return mapped

    def accumulate(dst, values):
        cx.issue('fill', dst, dst, 0.)
        _conv.scatter_add_static(cx, dst, axis, values)

    base = project(velocity)
    spring = binary('mul', stiffness, stretch)
    cx.issue('sub', measured, initial, base)
    cx.issue('mul', measured, damping, measured)
    cx.issue('add', measured, spring, measured)
    cx.issue('mul', measured, gear, measured)
    impedance = timed(stiffness)
    cx.issue('add', impedance, damping, impedance)
    target = emit_recip(cx, gear)
    cx.issue('mul', target, goal, target)
    disabled = binary('le', ki, 0.)
    bias = cx.temp(*ki.shape)
    clip(history, minimum, maximum, bias)
    zero = binary('fill', ki, 0.)
    cx.issue('copy_if', bias, zero, disabled)
    cx.release(zero)

    def response(drive, gain):
        resistance = inertia
        if gain is not None:
            resistance = timed(kd)
            cx.issue('add', resistance, inertia, resistance)
        inverse = emit_recip(cx, resistance)
        mobility = timed(inverse)
        cx.release(inverse)
        if gain is not None:
            cx.release(resistance)
            cx.issue('mul', rotor, kd, initial)
            cx.issue('sub', rotor, drive, rotor)
            cx.issue('mul', rotor, mobility, rotor)
        else:
            cx.issue('mul', rotor, mobility, drive)
        cx.issue('add', rotor, initial, rotor)
        denominator = binary('mul', impedance, mobility)
        if gain is not None:
            cx.issue('mul', denominator, denominator, gain)
            cx.issue('mul', mobility, mobility, gain)
        cx.issue('offset', denominator, denominator, 1.)
        reciprocal = emit_recip(cx, denominator)
        cx.release(denominator)
        slope = binary('mul', impedance, reciprocal)
        cx.issue('sub', force, rotor, base)
        cx.issue('mul', force, impedance, force)
        cx.issue('add', force, spring, force)
        cx.issue('mul', force, force, reciprocal)
        cx.release(reciprocal)

        diagonal = timed(slope)
        cx.issue('mul', diagonal, diagonal, gear)
        cx.issue('mul', diagonal, gear, diagonal)
        accumulate(total, diagonal)
        cx.release(diagonal)
        effective = binary('copy', mass)
        for index in sorted(set(axis)):
            entry = effective.rows(index, 1).cols(index)
            cx.issue('add', entry, entry, total.rows(index, 1))
        cx.issue('mul', transmitted, force, gear)
        accumulate(load, transmitted)
        cx.issue('add', load, applied, load)
        cx.issue('mul_rows', load, load, dt)
        pivots, failed = _chol.emit_factor(cx, effective)
        _chol.emit_solve(cx, effective, pivots, load)
        for tile in (effective, pivots, failed):
            cx.release(tile)
        delta = _conv.gather_static(cx, load, axis)
        cx.issue('mul', slope, slope, gear)
        cx.issue('mul', slope, slope, delta)
        cx.issue('sub', force, force, slope)
        cx.issue('mul', mobility, mobility, force)
        cx.issue('sub', rotor, rotor, mobility)
        for tile in (delta, slope, mobility):
            cx.release(tile)

    gain = binary('offset', kp, 1.)
    cx.issue('mul', request, gain, target)
    cx.issue('add', request, request, bias)
    response(request, gain)
    cx.release(gain)
    cx.issue('sub', request, target, force)
    cx.issue('mul', request, kp, request)
    cx.issue('add', request, target, request)
    cx.issue('mul', rotor, kd, rotor)
    cx.issue('sub', request, request, rotor)
    cx.issue('add', request, request, bias)
    clip(request, lower, upper, motor, saturated)
    response(motor, None)
    cx.issue('add', load, velocity, load)
    end = project(load)
    cx.issue('sub', deflection, rotor, end)
    cx.issue('mul_rows', deflection, deflection, dt)
    cx.issue('add', deflection, stretch, deflection)
    cx.issue('mul', transmitted, gear, force)
    accumulate(total, transmitted)
    cx.issue('sub', updated, target, force)
    cx.issue('mul', updated, ki, updated)
    rate = binary('sub', motor, request)
    cx.issue('mul', rate, backcalc, rate)
    cx.issue('add', rate, updated, rate)
    cx.issue('mul_rows', rate, rate, dt)
    cx.issue('add', rate, bias, rate)
    clip(rate, minimum, maximum, updated)
    cx.issue('copy_if', updated, history, disabled)
    for tile in (base, spring, impedance, target, disabled, bias, end, rate):
        cx.release(tile)


def build(m=None, G=1, *, nv=None, axis=None):
    if m is not None:
        size = m.nv if nv is None else nv
        mapping = tuple(m.axis if axis is None else axis)
        return m.cache((__name__, G, size, mapping), lambda: build(G=G, nv=size, axis=mapping))
    indices = np.asarray(axis)
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in 'iu'
            or any(not 0 <= index < nv for index in indices.tolist())):
        raise ValueError('expected one valid load axis per rotor')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*_shape(name, nv, indices.size))
    emit(cx, tuple(indices.tolist()))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    flag = cx.fields['saturated'].slot
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(mass, velocity, applied, rotor, stretch, gear, inertia, stiffness, damping, goal, kp, kd,
               dt, lower, upper, history, ki, backcalc, minimum, maximum):
        inputs = (mass, velocity, applied, rotor, stretch, gear, inertia, stiffness, damping, goal, kp, kd,
                  dt, lower, upper, history, ki, backcalc, minimum, maximum)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == flag else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(inertia, qvel, qfrc_applied, rotor_velocity, deflection, axis, gear, rotor_inertia,
         stiffness, damping, target_force, kp, kd, timestep, *, torque_min=-np.inf, torque_max=np.inf,
         integral=0, ki=0, backcalc=0, integral_min=-np.inf, integral_max=np.inf):
    """Broadcast runtime fields only; axis belongs to the compiled topology."""
    inertia = np.asarray(inertia)
    if inertia.dtype != np.float32 or inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2]:
        raise ValueError('expected a square float32 inertia batch')
    nenv, nv = inertia.shape[:2]
    values = (inertia, qvel, qfrc_applied, rotor_velocity, deflection, gear, rotor_inertia, stiffness,
              damping, target_force, kp, kd, timestep, torque_min, torque_max, integral, ki, backcalc,
              integral_min, integral_max)

    def shape(name):
        rows, width = _shape(name, nv, len(axis))
        if name == 'timestep':
            return (nenv,)
        return (nenv, rows, width) if name == 'inertia' else (nenv, rows)

    inputs = [np.broadcast_to(np.asarray(value, np.float32), shape(name))
              for name, value in zip(BINDING.reads, values, strict=True)]
    outputs = [np.empty(shape(name), bool if name == 'saturated' else np.float32) for name in BINDING.writes]
    return _Data(nenv, np.float32, *inputs, *outputs)


def step(inertia, qvel, qfrc_applied, rotor_velocity, deflection, axis, *args, **kwargs):
    data = bind(inertia, qvel, qfrc_applied, rotor_velocity, deflection, axis, *args, **kwargs)
    result = build(nv=data.inertia.shape[1], axis=axis).simulate(data)
    return ElasticForceResult(*(getattr(result, name) for name in BINDING.writes))
