"""Directional transmission losses on standalone, environment-major drive arrays."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'drive_power_efficiency',
    ('actuator_moment', 'qvel', 'drive_torque', 'drive_efficiency', 'regen_efficiency'),
    ('actuator_velocity', 'actuator_force', 'qfrc_actuator', 'drive_power', 'output_power', 'loss_power',
     'driving', 'regenerating', 'no_response', 'invalid_input'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(actuator_moment, qvel, drive_torque, drive_efficiency, regen_efficiency):
    """Pack inputs; invalid_input marks environments whose results must be discarded."""
    moment, speed, torque = map(np.asarray, (actuator_moment, qvel, drive_torque))
    nenv, nu, nv = moment.shape
    if speed.shape != (nenv, nv) or torque.shape != (nenv, nu):
        raise ValueError('inconsistent velocity or drive torque shape')
    if any(array.dtype != np.float32 for array in (moment, speed, torque)):
        raise TypeError('kernel requires float32 inputs')
    efficiencies = []
    for value in (drive_efficiency, regen_efficiency):
        array = np.asarray(value)
        if array.dtype.kind not in 'fiu':
            raise ValueError('expected numeric efficiency')
        efficiencies.append(np.broadcast_to(array.astype(np.float32, copy=False), torque.shape))
    outputs = [np.empty_like(speed if name == 'qfrc_actuator' else torque) for name in BINDING.writes[:6]]
    masks = [np.empty(torque.shape, np.int32) for _ in range(3)]
    return _Data(nenv, np.float32, moment, speed, torque, *efficiencies, *outputs, *masks, np.empty(nenv, np.int32))


def _finite_rows(cx, source):
    exponent = cx.binary('mask_bits', source, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    safe = cx.select(exponent, source, 0.)
    valid = cx.temp(source.shape[0], 1)
    cx.issue('min_cols', valid, exponent)
    cx.release(exponent)
    return safe, valid


def _safe_inputs(cx, moment, speed, torque, drive, regen, invalid):
    moment, valid = _finite_rows(cx, moment)
    torque, finite = _finite_rows(cx, torque)
    cx.issue('mul', valid, valid, finite)
    cx.release(finite)
    zero = cx.binary('fill', torque, 0.)
    for efficiency in (drive, regen):
        good = cx.binary('greater', efficiency, zero)
        cx.issue('mul', valid, valid, good)
        cx.issue('le', good, efficiency, 1.)
        cx.issue('mul', valid, valid, good)
        cx.release(good)
    cx.release(zero)
    speed, entire = _finite_rows(cx, speed)
    cx.issue('mul_rows', valid, valid, entire)
    for channel in range(moment.shape[0]):
        cx.issue('mul', entire, entire, valid.rows(channel, 1))
    cx.issue('lt', entire, entire, 1.)
    cx.issue('copy', invalid, entire)
    cx.release(entire)
    return moment, speed, torque, valid


def emit(cx, model=None, constants=None):
    """Emit J v, per-channel transmission and J transpose f into resident fields."""
    fields = cx.fields
    moment, speed, torque, drive, regen = (fields[name] for name in BINDING.reads)
    velocity, force, load, source, output, loss = (fields[name] for name in BINDING.writes[:6])
    nu, nv = moment.shape
    moment, speed, torque, active = _safe_inputs(cx, moment, speed, torque, drive, regen, fields['invalid_input'])
    products = cx.binary('mul_rows', moment, speed)
    cx.release(speed)
    cx.issue('sum_cols', velocity, products)
    cx.release(products)

    for value in (velocity, torque):
        magnitude = cx.binary('mask_bits', value, 0x7fffffff)
        nonzero = cx.select(magnitude, active, 0.)
        cx.release(magnitude)
        cx.release(active)
        active = nonzero
    idle = cx.binary('lt', active, 1.)
    cx.issue('copy', fields['no_response'], idle)
    cx.release(idle)
    reverse = cx.binary('signbit', velocity)
    negative = cx.binary('signbit', torque)
    cx.issue('sub', reverse, reverse, negative)
    cx.release(negative)
    cx.issue('mul', reverse, reverse, reverse)
    cx.issue('mul', reverse, reverse, active)
    cx.issue('sub', active, active, reverse)
    cx.issue('copy', fields['driving'], active)
    cx.issue('copy', fields['regenerating'], reverse)

    cx.issue('copy', force, torque)
    driven = cx.select(active, drive, 1.)
    cx.issue('mul', driven, torque, driven)
    cx.issue('copy_if', force, driven, active)
    cx.release(driven)
    cx.release(active)
    lossy = cx.binary('lt', regen, 1.)
    cx.issue('mul', reverse, reverse, lossy)
    cx.release(lossy)
    denominator = cx.select(reverse, regen, 1.)
    returned = prim_recip.emit_div(cx, torque, denominator)
    cx.issue('copy_if', force, returned, reverse)
    cx.release(returned)
    cx.release(denominator)
    cx.release(reverse)
    cx.issue('mul', source, torque, velocity)
    cx.release(torque)
    cx.issue('mul', output, force, velocity)
    cx.issue('sub', loss, source, output)

    contributions = cx.temp(nu, nv)
    for axis in range(nv):
        cx.issue('mul', contributions.cols(axis), moment.cols(axis), force)
    cx.release(moment)
    cx.issue('copy', load, contributions.rows(0, 1))
    for channel in range(1, nu):
        cx.issue('add', load, load, contributions.rows(channel, 1))
    cx.release(contributions)


def build(m=None, G=1, *, nu=None, nv=None):
    """Specialize by drive row count and number of generalized velocities."""
    if m is not None:
        if nu is None:
            nu = m.nout if hasattr(m, 'nout') else m.nu
        if nv is None:
            nv = m.nv
        return m.cache((__name__, G, nu, nv), lambda: build(G=G, nu=nu, nv=nv))
    if any(type(size) is not int or size < 1 for size in (nu, nv)):
        raise ValueError('nu and nv must be positive integers')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        rows = 1 if name in ('qvel', 'qfrc_actuator', 'invalid_input') else nu
        width = nv if name in ('actuator_moment', 'qvel', 'qfrc_actuator') else 1
        dtype = nl.int32 if name in BINDING.writes[6:] else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, drive_torque, drive_efficiency, regen_efficiency):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (actuator_moment, qvel, drive_torque, drive_efficiency, regen_efficiency)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])
