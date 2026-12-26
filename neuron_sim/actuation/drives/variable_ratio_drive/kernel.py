"""Runtime variable-ratio drive with separate load and ratio-setter ports."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

VariableRatioResult = namedtuple('VariableRatioResult', (
    'ratio', 'ratio_rate', 'input_length', 'adjustment_velocity', 'input_velocity', 'motor_torque',
    'saturated', 'actuator_force', 'qfrc_actuator', 'adjustment_force', 'shaft_power', 'load_power',
    'adjustment_power', 'adjustment_work', 'loss_power', 'history'))
_TABLES = ('speed', 'drive', 'brake')
BINDING = Binding('variable_ratio_drive', (
    'actuator_length', 'actuator_moment', 'qvel', 'command', 'previous', 'target', 'dt', 'rise', 'fall',
    'lower', 'upper', *_TABLES, 'drive_efficiency', 'regen_efficiency'), VariableRatioResult._fields)
_DriveData = make_data_class(BINDING.reads + BINDING.writes)


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _clip(cx, value, low, high):
    result = cx.binary('copy', value)
    for left, right, bound in ((low, value, low), (value, high, high)):
        mask = cx.binary('greater', left, right)
        cx.issue('copy_if', result, bound, mask)
        cx.release(mask)
    return result


def _advance(cx):
    fields = cx.fields
    start, dt = fields['previous'], fields['dt']
    low = cx.binary('mul', fields['fall'], dt)
    high = cx.binary('mul', fields['rise'], dt)
    cx.issue('sub', low, start, low)
    cx.issue('add', high, start, high)
    limited = _clip(cx, fields['target'], low, high)
    cx.release(low)
    cx.release(high)
    ratio = _clip(cx, limited, fields['lower'], fields['upper'])
    cx.release(limited)
    delta = cx.binary('sub', ratio, start)
    frozen = cx.binary('le', dt, 0.)
    safe = cx.binary('add', dt, frozen)
    cx.release(frozen)
    rate = emit_div(cx, delta, safe, seed=_vector_recip, steps=0)
    fields.update(ratio=ratio, ratio_rate=rate, history=cx.binary('copy', ratio))
    cx.release(safe)
    return delta


def _envelope(cx, braking, magnitude):
    fields = cx.fields
    speed, drive, brake = (fields[name] for name in _TABLES)
    bounds = [cx.binary('copy', speed.cols(index)) for index in (0, 1)]
    limits = [cx.select(braking, brake.cols(index), drive.cols(index)) for index in (0, 1)]
    for index in range(1, speed.shape[1] - 1):
        higher = cx.binary('greater', magnitude, speed.cols(index))
        next_limit = cx.select(braking, brake.cols(index + 1), drive.cols(index + 1))
        for pair, new in ((bounds, speed.cols(index + 1)), (limits, next_limit)):
            cx.issue('copy_if', pair[0], pair[1], higher)
            cx.issue('copy_if', pair[1], new, higher)
        cx.release(next_limit)
        cx.release(higher)
    start, end = bounds
    left, right = limits
    inside = cx.binary('greater', end, magnitude)
    cx.issue('sub', magnitude, magnitude, start)
    cx.issue('sub', end, end, start)
    fraction = emit_div(cx, magnitude, end)
    for tile in (start, end, magnitude):
        cx.release(tile)
    weight = cx.select(inside, fraction, 1.)
    cx.release(inside)
    cx.release(fraction)
    cx.issue('mul', right, right, weight)
    cx.issue('scale', weight, weight, -1.)
    cx.issue('offset', weight, weight, 1.)
    cx.issue('mul', left, left, weight)
    cx.issue('add', left, left, right)
    cx.release(weight)
    cx.release(right)
    return left


def _motor(cx):
    fields = cx.fields
    shaft, command = fields['input_velocity'], fields['command']
    negative = cx.binary('lt', shaft, 0.)
    directed = cx.binary('neg', command)
    request = cx.select(negative, directed, command)
    cx.release(negative)
    cx.release(directed)
    zero = cx.binary('fill', shaft, 0.)
    magnitude = cx.binary('abs', shaft)
    moving = cx.binary('greater', magnitude, zero)
    cx.release(zero)
    braking = cx.binary('lt', request, 0.)
    cx.issue('mul', braking, braking, moving)
    cx.release(request)
    limit = _envelope(cx, braking, magnitude)
    absolute = cx.binary('abs', command)
    saturated = cx.temp(*command.shape, nl.int32)
    cx.issue('greater', saturated, absolute, limit)
    cx.release(absolute)
    lower = cx.binary('neg', limit)
    torque = _clip(cx, command, lower, limit)
    cx.release(lower)
    cx.release(limit)
    driven = cx.binary('mul', torque, fields['drive_efficiency'])
    returned = emit_div(cx, torque, fields['regen_efficiency'], seed=_vector_recip, steps=0)
    cx.issue('copy_if', driven, returned, braking)
    cx.release(braking)
    cx.release(returned)
    effort = cx.select(moving, driven, torque)
    cx.release(moving)
    cx.release(driven)
    fields.update(motor_torque=torque, saturated=saturated, shaft_power=cx.binary('mul', torque, shaft))
    return effort


def emit(cx):
    """Consume resident runtime inputs and leave all sixteen results in SBUF."""
    fields = cx.fields
    delta = _advance(cx)
    length, moment = fields['actuator_length'], fields['actuator_moment']
    ratio, rate = fields['ratio'], fields['ratio_rate']
    nu, nv = moment.shape
    products = cx.binary('mul_rows', moment, fields['qvel'])
    velocity = cx.temp(nu, 1)
    cx.issue('sum_cols', velocity, products)
    cx.release(products)
    extra = cx.binary('mul', length, rate)
    shaft = cx.binary('mul', ratio, velocity)
    cx.issue('add', shaft, shaft, extra)
    fields.update(input_length=cx.binary('mul', length, ratio), adjustment_velocity=extra, input_velocity=shaft)
    effort = _motor(cx)
    force = cx.binary('mul', effort, ratio)
    reaction = cx.binary('mul', effort, length)
    output = cx.binary('mul', effort, shaft)
    cx.release(effort)
    fields.update(actuator_force=force, adjustment_force=reaction, load_power=cx.binary('mul', force, velocity),
                  adjustment_power=cx.binary('mul', reaction, rate), adjustment_work=cx.binary('mul', reaction, delta),
                  loss_power=cx.binary('sub', fields['shaft_power'], output))
    for tile in (delta, velocity, output):
        cx.release(tile)
    load = cx.temp(1, nv)
    terms = cx.temp(nu, nv)
    for col in range(nv):
        cx.issue('mul', terms.cols(col), moment.cols(col), force)
    cx.issue('copy', load, terms.rows(0, 1))
    for row in range(1, nu):
        cx.issue('add', load, load, terms.rows(row, 1))
    cx.release(terms)
    fields['qfrc_actuator'] = load


def build(nu, nv, nk, G=1):
    """Specialize only the number of drives, DOFs and envelope knots."""
    if any(type(size) is not int or size < 1 for size in (nu, nv, nk)) or nk < 2:
        raise ValueError('expected positive drive and DOF counts and at least two knots')
    cx = _conv.Context(G)
    sizes = dict(actuator_moment=(nu, nv), qvel=(1, nv), **dict.fromkeys(_TABLES, (nu, nk)))
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)))
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(actuator_length, actuator_moment, qvel, command, previous, target, dt, rise, fall, lower, upper,
               speed, drive, brake, drive_efficiency, regen_efficiency):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((actuator_length, actuator_moment, qvel, command, previous, target, dt, rise,
                                        fall, lower, upper, speed, drive, brake, drive_efficiency, regen_efficiency)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)])


def prepare(actuator_length, actuator_moment, qvel, command, previous, target, dt, rise, fall, lower, upper,
            speed, drive, brake, drive_efficiency, regen_efficiency):
    """Pack arrays without evaluating the transmission on the host."""
    nenv, nu = previous.shape
    arrays = (actuator_length, actuator_moment, qvel, command, previous, target, speed, drive, brake)
    if any(value.dtype != np.float32 or not np.isfinite(value).all() for value in arrays):
        raise ValueError('expected finite float32 drive inputs')
    if (qvel.ndim != 2 or qvel.shape[0] != nenv or actuator_moment.shape != (nenv, nu, qvel.shape[1])
            or any(value.shape != previous.shape for value in (actuator_length, command, target))):
        raise ValueError('inconsistent drive shapes')
    if (speed.ndim != 2 or speed.shape[0] != nu or speed.shape[1] < 2 or drive.shape != speed.shape
            or brake.shape != speed.shape or np.any(speed[:, 0] != 0) or np.any(speed[:, 1:] <= speed[:, :-1])
            or np.any(drive < 0) or np.any(brake < 0) or np.any(drive[:, -1] != 0)):
        raise ValueError('invalid motor tables')
    if np.ndim(dt) or dt < 0:
        raise ValueError('expected nonnegative scalar timestep')
    params = [np.broadcast_to(np.asarray(value, np.float32), previous.shape)
              for value in (dt, rise, fall, lower, upper, drive_efficiency, regen_efficiency)]
    if (not all(np.isfinite(value).all() for value in params) or any(np.any(value < 0) for value in params[1:3])
            or np.any(previous < params[3]) or np.any(previous > params[4])
            or any(np.any((value <= 0) | (value > 1)) for value in params[5:])):
        raise ValueError('invalid rate, ratio history, bounds or efficiency')
    tables = [np.broadcast_to(value, (nenv, *speed.shape)) for value in (speed, drive, brake)]
    outputs = [np.empty(qvel.shape if name == 'qfrc_actuator' else previous.shape,
                        bool if name == 'saturated' else np.float32) for name in BINDING.writes]
    return _DriveData(nenv, np.dtype(np.float32), *arrays[:6], *params[:5], *tables, *params[5:], *outputs)


def run(*args, **kwargs):
    data = prepare(*args, **kwargs)
    result = build(data.previous.shape[1], data.qvel.shape[1], data.speed.shape[2]).simulate(data)
    return VariableRatioResult(*(getattr(result, name) for name in BINDING.writes))
