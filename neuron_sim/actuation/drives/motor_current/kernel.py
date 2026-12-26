"""Standalone DC motor step with runtime circuit parameters and current history."""

from math import factorial
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class MotorCurrentResult(NamedTuple):
    actuator_velocity: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    electrical_power: np.ndarray
    copper_loss: np.ndarray
    history: np.ndarray


BINDING = Binding('motor_current', ('actuator_moment', 'qvel', 'voltage', 'previous', 'timestep', 'resistance',
                                    'inductance', 'torque_constant', 'voltage_limit', 'current_limit'),
                  MotorCurrentResult._fields)
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)


def _limit(cx, value, bound):
    negative = cx.binary('neg', bound)
    for upper, lower, replacement in ((value, bound, bound), (negative, value, negative)):
        outside = cx.binary('greater', upper, lower)
        cx.issue('copy_if', value, replacement, outside)
        cx.release(outside)
    cx.release(negative)


def _decay(cx, exponent):
    """Evaluate expm1(x/4) on [-1, 0], then double twice; use exp for the tail."""
    small = cx.binary('ge', exponent, -4.)
    arg = cx.select(small, exponent, 0.)
    cx.issue('scale', arg, arg, 0.25)
    series = cx.binary('scale', arg, 1 / factorial(11))
    for degree in range(10, 0, -1):
        cx.issue('offset', series, series, 1 / factorial(degree))
        cx.issue('mul', series, series, arg)
    for _ in range(2):
        cx.issue('offset', arg, series, 2.)
        cx.issue('mul', series, series, arg)
    decay = emit_exp(cx, exponent)
    cx.issue('offset', arg, series, 1.)
    cx.issue('copy_if', decay, arg, small)
    cx.release(arg)
    result = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', result, series, small)
    cx.release(series)
    cx.release(small)
    return decay, result


def emit(cx, model, constants):
    fields = cx.fields
    moment, speed = fields['actuator_moment'], fields['actuator_velocity']
    products = cx.binary('mul_rows', moment, fields['qvel'])
    cx.issue('sum_cols', speed, products)
    cx.release(products)

    voltage, current = fields['voltage'], fields['current']
    resistance, inductance = fields['resistance'], fields['inductance']
    constant = fields['torque_constant']
    _limit(cx, voltage, fields['voltage_limit'])
    cx.issue('mul', current, constant, speed)
    cx.issue('sub', current, voltage, current)
    equilibrium = emit_div(cx, current, resistance)

    instant = cx.binary('le', inductance, 0.)
    one = cx.binary('fill', inductance, 1.)
    safe = cx.select(instant, one, inductance)
    cx.release(one)
    cx.issue('mul_rows', current, resistance, fields['timestep'])
    cx.issue('neg', current, current)
    exponent = emit_div(cx, current, safe)
    cx.release(safe)
    decay, change = _decay(cx, exponent)
    cx.release(exponent)
    cx.issue('mul', current, fields['previous'], decay)
    cx.release(decay)
    cx.issue('mul', change, change, equilibrium)
    cx.issue('sub', current, current, change)
    cx.release(change)
    cx.issue('copy_if', current, equilibrium, instant)
    cx.release(instant)
    cx.release(equilibrium)
    _limit(cx, current, fields['current_limit'])
    cx.issue('copy', fields['history'], current)
    force, load = fields['actuator_force'], fields['qfrc_actuator']
    cx.issue('mul', force, constant, current)
    cx.issue('mul', fields['electrical_power'], voltage, current)
    loss = fields['copper_loss']
    cx.issue('mul', loss, current, current)
    cx.issue('mul', loss, resistance, loss)

    contributions = cx.temp(*moment.shape)
    for axis in range(model.nv):
        cx.issue('mul', contributions.cols(axis), moment.cols(axis), force)
    cx.issue('copy', load, contributions.rows(0, 1))
    for motor in range(1, model.nu):
        cx.issue('add', load, load, contributions.rows(motor, 1))
    cx.release(contributions)


def build(m, G=1):
    cx = conv.Context(G)
    sizes = {'actuator_moment': (m.nu, m.nv), 'qvel': (1, m.nv), 'qfrc_actuator': (1, m.nv), 'timestep': (1, 1)}
    for name in _FIELDS:
        cx.fields[name] = cx.temp(*sizes.get(name, (m.nu, 1)))
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def motor_kernel(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
                     torque_constant, voltage_limit, current_limit):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
                torque_constant, voltage_limit, current_limit)
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       motor_kernel, shapes[:inputs])


def pack(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
         torque_constant, voltage_limit, current_limit):
    """Expand shared inputs to environment views for Kernel.batches."""
    nenv, nu, nv = actuator_moment.shape
    params = resistance, inductance, torque_constant, voltage_limit, current_limit
    if qvel.shape != (nenv, nv) or voltage.shape != (nenv, nu) or previous.shape != voltage.shape:
        raise ValueError('inconsistent velocity, voltage or current shape')
    if any(param.shape != (nu,) for param in params):
        raise ValueError('expected (nu,) motor parameters')
    for field in (actuator_moment, qvel, voltage, previous, *params):
        if field.dtype != np.float32 or not np.isfinite(field).all():
            raise ValueError('expected finite float32 arrays')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    if (resistance <= 0).any() or any((field < 0).any() for field in (inductance, voltage_limit, current_limit)):
        raise ValueError('invalid motor parameters')
    shared = (np.broadcast_to(param, voltage.shape) for param in params)
    empty = (np.empty_like(qvel if name == 'qfrc_actuator' else voltage)
             for name in BINDING.writes if name != 'voltage')
    return _Data(nenv, np.float32, actuator_moment, qvel, voltage, previous, np.broadcast_to(dt, (nenv,)),
                 *shared, *empty)


def run(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
        torque_constant, voltage_limit, current_limit) -> MotorCurrentResult:
    data = pack(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
                torque_constant, voltage_limit, current_limit)
    result = build(SimpleNamespace(nu=voltage.shape[1], nv=qvel.shape[1])).simulate(data)
    return MotorCurrentResult(*(getattr(result, name) for name in BINDING.writes))
