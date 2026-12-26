"""Two unilateral spans and a driven, travel-limited rotor per environment."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableDynamicPulley(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    center: np.ndarray
    length: np.ndarray
    actual_change: np.ndarray
    angle: np.ndarray
    angular_velocity: np.ndarray
    tension: np.ndarray
    cable_torque: np.ndarray
    stop_torque: np.ndarray
    support_reaction: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray


BINDING = Binding('cable_dynamic_pulley', (
    'position', 'velocity', 'inv_mass', 'center', 'center_velocity', 'length', 'radius', 'inertia',
    'angle', 'angular_velocity', 'drive_torque', 'dt', 'min_length', 'max_length', 'external_force', 'guide_offset',
), CableDynamicPulley._fields)
_CableData = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


def _shape(name):
    if name in ('position', 'velocity', 'external_force', 'guide_offset', 'reaction'):
        return (2, 3)
    if name in ('center', 'center_velocity', 'support_reaction'):
        return (3,)
    if name in ('inv_mass', 'length', 'min_length', 'max_length', 'actual_change', 'tension', 'no_response'):
        return (2,)
    return ()


def _clip(cx, value, lower, upper):
    mask = cx.binary('greater', lower, value)
    cx.issue('copy_if', value, lower, mask)
    cx.issue('greater', mask, value, upper)
    cx.issue('copy_if', value, upper, mask)
    cx.release(mask)


def _exchange(cx, gap, mass):
    """Test the increasing balance residual at both slack boundaries before clipping."""
    fields = cx.fields
    radius, inertia, dt = fields['radius'], fields['inertia'], fields['dt']
    inverse = emit_recip(cx, inertia)
    free = cx.binary('mul', dt, fields['drive_torque'])
    cx.issue('mul', free, free, inverse)
    cx.release(inverse)
    cx.issue('add', free, fields['angular_velocity'], free)
    work = cx.binary('mul', radius, dt)
    cx.issue('mul', free, work, free)
    cx.issue('mul', work, radius, radius)
    rim = emit_recip(cx, work)
    cx.issue('mul', rim, inertia, rim)
    left, right = gap.rows(0, 1), gap.rows(1, 1)
    overlap = cx.binary('add', left, right)
    zero = cx.binary('fill', overlap, 0.)
    mask = cx.binary('lt', overlap, 0.)
    cx.issue('copy_if', overlap, zero, mask)
    numerator = cx.binary('mul', rim, free)
    denominator = cx.binary('copy', rim)
    for side, boundary, sign in ((0, left, 'sub'), (1, right, 'add')):
        cx.issue(sign, work, boundary, free)
        cx.issue('mul', work, work, rim)
        other = cx.binary('mul', mass.rows(1 - side, 1), overlap)
        cx.issue('add', work, work, other)
        cx.issue('greater', mask, work, zero)
        cx.release(other)
        work_mass = cx.binary('mul', mass.rows(side, 1), mask)
        cx.issue('add', denominator, denominator, work_mass)
        cx.issue('mul', work, work_mass, boundary)
        cx.issue('sub' if side else 'add', numerator, numerator, work)
        cx.release(work_mass)
    for tile in (work, mask, zero, overlap, gap, free, rim):
        cx.release(tile)
    trial = emit_recip(cx, denominator)
    cx.issue('mul', trial, numerator, trial)
    cx.release(numerator)
    cx.release(denominator)
    return trial


def emit(cx):
    fields = cx.fields
    (position, velocity, weights, center, motion, length, radius, inertia, angle, speed, drive, dt,
     lower, upper, force, offset) = (fields[name] for name in BINDING.reads)
    fixed = cx.temp(2, 1, nl.int32)
    cx.issue('le', fixed, weights, 0.)
    movable = cx.binary('lt', fixed, 1.)
    mass = emit_recip_or(cx, weights, movable, 0.)
    hub = cx.temp(1, 3)
    predicted, direction, reaction = (cx.temp(2, 3) for _ in range(3))
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        origin = hub.cols(axis)
        cx.issue('mul', origin, motion.cols(axis), dt)
        cx.issue('add', origin, center.cols(axis), origin)
        point = predicted.cols(axis)
        cx.issue('mul', point, weights, force.cols(axis))
        cx.issue('mul_rows', point, point, dt)
        cx.issue('add', point, velocity.cols(axis), point)
        cx.issue('mul_rows', point, point, dt)
        cx.issue('add', point, position.cols(axis), point)
        cx.issue('copy_if', point, position.cols(axis), fixed)
        span = direction.cols(axis)
        cx.issue('neg', span, force.cols(axis))
        cx.issue('copy_if', reaction.cols(axis), span, fixed)
        for side in range(2):
            cx.issue('add', span.rows(side, 1), origin, offset.rows(side, 1).cols(axis))
        cx.issue('sub', span, point, span)
    distance, defined = _unit_and_length(cx, direction)
    cx.release(defined)
    trial = _exchange(cx, cx.binary('sub', distance, length), mass)
    change = cx.temp(2, 1)
    transfer = change.rows(0, 1)
    cx.issue('copy', transfer, trial)
    minimum = cx.binary('sub', lower, length)
    maximum = cx.binary('sub', upper, length)
    _clip(cx, transfer, minimum.rows(0, 1), maximum.rows(0, 1))
    cx.issue('neg', minimum, minimum)
    cx.issue('neg', maximum, maximum)
    _clip(cx, transfer, maximum.rows(1, 1), minimum.rows(1, 1))
    cx.release(minimum)
    cx.release(maximum)
    cx.issue('neg', change.rows(1, 1), transfer)
    available = cx.binary('add', length, change)
    _clip(cx, available, lower, upper)
    taut = cx.binary('greater', distance, available)
    cx.issue('mul', taut, taut, movable)
    cx.release(movable)
    cx.issue('sub', distance, distance, available)
    correction = cx.select(taut, distance, 0.)
    cx.release(taut)
    cx.release(distance)
    squared = cx.binary('mul', dt, dt)
    inverse = emit_recip(cx, squared)
    cx.release(squared)
    tension = cx.binary('mul', mass, correction)
    cx.release(mass)
    cx.issue('mul_rows', tension, tension, inverse)
    cx.release(inverse)
    inv_dt = emit_recip(cx, dt)
    recovered, support = cx.temp(2, 3), cx.temp(1, 3)
    for axis in range(3):
        work = recovered.cols(axis)
        point = predicted.cols(axis)
        cx.issue('mul', work, correction, direction.cols(axis))
        cx.issue('sub', point, point, work)
        cx.issue('sub', work, point, position.cols(axis))
        cx.issue('mul_rows', work, work, inv_dt)
        cx.issue('mul', direction.cols(axis), direction.cols(axis), tension)
    cx.issue('add', support, direction.rows(0, 1), direction.rows(1, 1))
    cx.issue('neg', support, support)
    cx.release(direction)
    cx.release(correction)
    rotation = emit_recip(cx, radius)
    cx.issue('mul', rotation, transfer, rotation)
    omega = cx.binary('mul', rotation, inv_dt)
    cx.issue('add', rotation, angle, rotation)
    torque = cx.binary('sub', tension.rows(0, 1), tension.rows(1, 1))
    cx.issue('mul', torque, radius, torque)
    residual = cx.binary('sub', omega, speed)
    cx.issue('mul', residual, inertia, residual)
    cx.issue('mul', residual, residual, inv_dt)
    cx.release(inv_dt)
    cx.issue('sub', residual, residual, drive)
    cx.issue('sub', residual, residual, torque)
    cx.issue('sub', trial, trial, transfer)
    cx.issue('mask_bits', trial, trial, 0x7fffffff)
    stop = cx.select(trial, residual, 0.)
    cx.release(residual)
    cx.release(trial)
    fields.update(position=predicted, velocity=recovered, center=hub, length=available, actual_change=change,
                  angle=rotation, angular_velocity=omega, tension=tension, cable_torque=torque, stop_torque=stop,
                  support_reaction=support, reaction=reaction, no_response=fixed)


def build(G=1):
    cx = _conv.Context(G)
    for name in BINDING.reads:
        shape = _shape(name)
        rows = 2 if shape and shape[0] == 2 else 1
        cx.fields[name] = cx.temp(rows, 3 if shape and shape[-1] == 3 else 1)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, inv_mass, center, center_velocity, length, radius, inertia, angle,
               angular_velocity, drive_torque, dt, min_length, max_length, external_force, guide_offset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, inv_mass, center, center_velocity, length, radius, inertia, angle,
                  angular_velocity, drive_torque, dt, min_length, max_length, external_force, guide_offset)
        for index, source in enumerate(inputs):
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


def _pack(position, velocity, inv_mass, center, center_velocity, length, radius, inertia, angle, angular_velocity,
          drive_torque, dt, min_length=0, max_length=None, external_force=0, guide_offset=0):
    if position.ndim != 3 or position.shape[1:] != (2, 3) or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, 2, 3) endpoint states')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise ValueError('expected float32 endpoint states')
    nenv = len(position)
    inputs = (position, velocity, inv_mass, center, center_velocity, length, radius, inertia, angle, angular_velocity,
              drive_torque, np.broadcast_to(dt, ()), min_length, max_length, external_force, guide_offset)
    fields = {}
    for name, value in zip(BINDING.reads, inputs, strict=True):
        shape = (nenv, *_shape(name))
        if name == 'max_length' and value is None:
            fields[name] = np.full(shape, np.inf, np.float32)
            continue
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all():
            raise ValueError('expected finite pulley inputs')
        if name in ('dt', 'radius', 'inertia') and (array <= 0).any():
            raise ValueError('expected positive dt, radius and inertia')
        fields[name] = array
    if ((fields['inv_mass'] < 0).any() or (fields['min_length'] < 0).any()
            or (fields['length'] < fields['min_length']).any() or (fields['length'] > fields['max_length']).any()):
        raise ValueError('expected nonnegative inverse masses and feasible length bounds')
    for name in BINDING.writes:
        if name not in fields:
            fields[name] = np.empty((nenv, *_shape(name)), bool if name == 'no_response' else np.float32)
    return _CableData(nenv, position.dtype, **fields)


def run(position, velocity, inv_mass, center, center_velocity, length, radius, inertia, angle, angular_velocity,
        drive_torque, dt, min_length=0, max_length=None, external_force=0, guide_offset=0):
    data = _pack(position, velocity, inv_mass, center, center_velocity, length, radius, inertia, angle,
                 angular_velocity, drive_torque, dt, min_length, max_length, external_force, guide_offset)
    result = build().simulate(data)
    return CableDynamicPulley(*(getattr(result, name) for name in BINDING.writes))
