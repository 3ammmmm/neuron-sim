"""Unilateral cable spring and guided endpoint with inelastic travel stops."""

from math import isfinite, prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class CableEndBuffer(NamedTuple):
    displacement: np.ndarray
    speed: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    axial_force: np.ndarray
    stop_force: np.ndarray
    support_reaction: np.ndarray
    endpoint_force: np.ndarray
    limit: np.ndarray
    released: np.ndarray


BINDING = Binding('cable_end_buffer', (
    'origin', 'axis', 'displacement', 'speed', 'other_position', 'rest_length', 'cable_stiffness',
    'mass', 'stiffness', 'damping', 'lower', 'upper', 'dt'), CableEndBuffer._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes[2:])
_VECTORS = ('origin', 'axis', 'other_position', 'position', 'velocity', 'support_reaction', 'endpoint_force')


def _along(cx, direction, amount):
    vector = cx.temp(*direction.shape)
    for col in range(3):
        cx.issue('mul', vector.cols(col), direction.cols(col), amount)
    return vector


def _pull(cx, direction):
    fields = cx.fields
    delta = _along(cx, direction, fields['displacement'])
    cx.issue('add', delta, fields['origin'], delta)
    cx.issue('sub', delta, fields['other_position'], delta)
    length, valid = _unit_and_length(cx, delta)
    cx.release(valid)
    stretched = cx.binary('greater', length, fields['rest_length'])
    cx.issue('sub', length, length, fields['rest_length'])
    cx.issue('mul', length, length, fields['cable_stiffness'])
    tension = cx.select(stretched, length, 0.)
    cx.release(length)
    cx.release(stretched)
    for col in range(3):
        cx.issue('mul', delta.cols(col), delta.cols(col), tension)
    cx.release(tension)
    return delta


def _travel(cx, trial, rate):
    fields = cx.fields
    entry = fields['displacement']
    limit = cx.binary('fill', entry, 0.)
    released = cx.binary('fill', entry, 0.)
    stopped = cx.binary('fill', entry, 0.)
    for side, bound in ((-1., fields['lower']), (1., fields['upper'])):
        inside = cx.binary('greater', trial, bound) if side < 0 else cx.binary('greater', bound, trial)
        was_inside = cx.binary('greater', entry, bound) if side < 0 else cx.binary('greater', bound, entry)
        cx.issue('le', was_inside, was_inside, 0.)
        cx.issue('mul', was_inside, was_inside, inside)
        cx.issue('add', released, released, was_inside)
        cx.release(was_inside)
        cx.issue('le', inside, inside, 0.)
        cx.issue('copy_if', trial, bound, inside)
        signed = cx.binary('scale', inside, side)
        cx.issue('add', limit, limit, signed)
        cx.issue('scale', signed, rate, -side)
        cx.issue('lt', signed, signed, 0.)
        cx.issue('mul', signed, signed, inside)
        cx.issue('add', stopped, stopped, signed)
        cx.release(signed)
        cx.release(inside)
    for name, value in (('limit', limit), ('released', released)):
        fields[name] = cx.temp(*entry.shape, nl.int32)
        cx.issue('copy', fields[name], value)
        cx.release(value)
    return stopped


def emit(cx):
    fields = cx.fields
    distance, speed, mass, dt = (fields[name] for name in ('displacement', 'speed', 'mass', 'dt'))
    direction = cx.binary('copy', fields['axis'])
    length, valid = _unit_and_length(cx, direction)
    cx.release(length)
    cx.release(valid)
    pull = _pull(cx, direction)
    axial = emit_dot3(cx, pull, direction)
    drive = cx.binary('mul', fields['stiffness'], distance)
    damper = cx.binary('mul', fields['damping'], speed)
    cx.issue('add', drive, drive, damper)
    cx.issue('sub', drive, axial, drive)
    cx.release(damper)
    impulse = cx.binary('mul', dt, drive)
    rate = emit_div(cx, impulse, mass)
    cx.release(impulse)
    cx.issue('add', rate, speed, rate)
    trial = cx.binary('mul', dt, rate)
    cx.issue('add', trial, distance, trial)
    stopped = _travel(cx, trial, rate)
    zero = cx.binary('fill', rate, 0.)
    cx.issue('copy_if', rate, zero, stopped)
    cx.release(zero)
    momentum = cx.binary('mul', mass, speed)
    arrest = emit_div(cx, momentum, dt)
    cx.release(momentum)
    cx.issue('neg', arrest, arrest)
    net = cx.select(stopped, arrest, drive)
    cx.release(stopped)
    cx.release(arrest)
    cx.issue('sub', drive, net, drive)
    endpoint = _along(cx, direction, net)
    cx.release(net)
    reaction = cx.binary('sub', endpoint, pull)
    cx.release(pull)
    position = _along(cx, direction, trial)
    cx.issue('add', position, fields['origin'], position)
    velocity = _along(cx, direction, rate)
    cx.release(direction)
    fields.update(displacement=trial, speed=rate, position=position, velocity=velocity, axial_force=axial,
                  stop_force=drive, support_reaction=reaction, endpoint_force=endpoint)


def build(nend=1, G=1):
    if type(nend) is not int or nend < 1:
        raise ValueError('expected a positive endpoint count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(nend, 3 if name in _VECTORS else 1)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(origin, axis, displacement, speed, other_position, rest_length, cable_stiffness,
               mass, stiffness, damping, lower, upper, dt):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (origin, axis, displacement, speed, other_position, rest_length, cable_stiffness,
                  mass, stiffness, damping, lower, upper, dt)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)])


def _pack(origin, axis, displacement, speed, other_position, rest_length, cable_stiffness,
          mass, stiffness, damping, lower, upper, dt):
    if other_position.ndim < 2 or other_position.shape[-1] != 3 or other_position.dtype != np.float32:
        raise ValueError('expected float32 other_position (nenv, ..., 3)')
    shape = other_position.shape[:-1]
    values = (origin, axis, displacement, speed, other_position, rest_length, cable_stiffness,
              mass, stiffness, damping, lower, upper, dt)
    inputs = {name: np.broadcast_to(np.asarray(value, np.float32), other_position.shape if name in _VECTORS else shape)
              for name, value in zip(BINDING.reads, values, strict=True)}
    if not all(isfinite(item) for value in inputs.values() for item in value.flat) or any(
            not any(vector) for vector in inputs['axis'].reshape(-1, 3)):
        raise ValueError('expected finite inputs and nonzero axes')
    if any(item <= 0 for name in ('mass', 'dt', 'rest_length') for item in inputs[name].flat) or any(
            item < 0 for name in ('stiffness', 'damping', 'cable_stiffness') for item in inputs[name].flat):
        raise ValueError('expected positive mass, dt, rest length and nonnegative coefficients')
    travel = zip(inputs['lower'].flat, inputs['displacement'].flat, inputs['upper'].flat, strict=True)
    if any(not (low < high and low <= entry <= high) for low, entry, high in travel):
        raise ValueError('expected ordered stops and displacement within travel')
    outputs = [np.empty(other_position.shape if name in _VECTORS else shape, np.float32)
               for name in BINDING.writes[2:-2]]
    return _CableData(shape[0], other_position.dtype, *inputs.values(), *outputs, np.empty(shape, np.int8),
                      np.empty(shape, bool))


def run(origin, axis, displacement, speed, other_position, rest_length, cable_stiffness,
        mass, stiffness, damping, lower, upper, dt):
    """Pull toward other_position by cable_stiffness * max(length - rest_length, 0) at entry."""
    data = _pack(origin, axis, displacement, speed, other_position, rest_length, cable_stiffness,
                 mass, stiffness, damping, lower, upper, dt)
    result = build(prod(data.speed.shape[1:])).simulate(data) if data.speed.size else data
    return CableEndBuffer(*(getattr(result, name) for name in BINDING.writes))
