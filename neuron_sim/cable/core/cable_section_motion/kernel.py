"""World-frame angular momentum and material-frame section integration."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableSectionMotion(NamedTuple):
    world_inertia: np.ndarray
    angular_momentum: np.ndarray
    gyro: np.ndarray
    edge_torque: np.ndarray
    reaction_torque: np.ndarray
    total_reaction: np.ndarray
    next_angular_momentum: np.ndarray
    next_omega: np.ndarray
    next_quat: np.ndarray


BINDING = Binding('cable_section_motion',
                  ('quat', 'omega', 'inertia', 'dt', 'endpoint_torque', 'offset', 'force', 'fixed'),
                  CableSectionMotion._fields)
_CableData = make_data_class((*BINDING.reads, *BINDING.writes))


def _world_tensor(cx, rotation, diagonal):
    scaled = cx.temp(*rotation.shape)
    for row in range(3):
        cx.issue('mul', scaled.cols(3 * row, 3), rotation.cols(3 * row, 3), diagonal)
    transpose = _math.emit_mat_t(cx, rotation)
    world = _math.emit_mat_mat(cx, scaled, transpose)
    cx.release(transpose)
    cx.release(scaled)
    return world


def _inverse_action(cx, rotation, inverse, vector):
    local = _math.emit_mat_t_vec(cx, rotation, vector)
    cx.issue('mul', local, local, inverse)
    result = _math.emit_mat_vec(cx, rotation, local)
    cx.release(local)
    return result


def _loads(cx, couples, arms, forces, fixed):
    ends = []
    for start in (0, 3):
        load = _math.emit_cross(cx, arms.cols(start, 3), forces.cols(start, 3))
        cx.issue('add', load, couples.cols(start, 3), load)
        ends.append(load)
    torque, other = ends
    cx.issue('add', torque, torque, other)
    cx.release(other)
    opposing = cx.binary('neg', torque)
    reaction = cx.binary('fill', torque, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposing.cols(axis), fixed)
    cx.release(opposing)
    total = cx.binary('copy', reaction.rows(0, 1))
    for edge in range(1, reaction.shape[0]):
        cx.issue('add', total, total, reaction.rows(edge, 1))
    cx.fields.update(edge_torque=torque, reaction_torque=reaction, total_reaction=total)
    return torque


def emit(cx):
    """Advance all resident sections, preserving caller-owned input slots."""
    quat, omega, inertia, dt, couples, arms, forces, fixed = (cx.fields[name] for name in BINDING.reads)
    torque = _loads(cx, couples, arms, forces, fixed)
    squares = cx.binary('mul', quat, quat)
    norm2 = cx.temp(quat.shape[0], 1)
    cx.issue('sum_cols', norm2, squares)
    cx.release(squares)
    factor = emit_rsqrt(cx, norm2)
    cx.release(norm2)
    unit = _math._scale(cx, factor, quat)
    cx.release(factor)
    rotation = _math.emit_quat_to_mat(cx, unit)
    world = _world_tensor(cx, rotation, inertia)
    momentum = _math.emit_mat_vec(cx, world, omega)
    gyro = _math.emit_cross(cx, omega, momentum)
    cx.fields.update(world_inertia=world, angular_momentum=momentum, gyro=gyro)

    inverse = emit_recip(cx, inertia)
    residual = cx.binary('sub', torque, gyro)
    acceleration = _inverse_action(cx, rotation, inverse, residual)
    cx.release(residual)
    prediction = _math.emit_scale_add(cx, omega, dt, acceleration)
    cx.release(acceleration)
    local_spin = _math.emit_mat_t_vec(cx, rotation, prediction)
    cx.release(prediction)
    cx.release(rotation)
    integrated = _math.emit_quat_integrate(cx, unit, local_spin, dt)
    cx.release(unit)
    cx.release(local_spin)
    advanced = _math._normalize_quat(cx, integrated)
    cx.release(integrated)
    updated = _math.emit_quat_to_mat(cx, advanced)
    next_momentum = _math.emit_scale_add(cx, momentum, dt, torque)
    spin = _inverse_action(cx, updated, inverse, next_momentum)
    cx.release(updated)
    cx.release(inverse)

    free = cx.binary('lt', fixed, 1.)
    magnitude = cx.binary('mask_bits', dt, 0x7fffffff)
    active = cx.select(magnitude, free, 0.)
    cx.release(free)
    cx.release(magnitude)
    for name, old, new in (('next_angular_momentum', momentum, next_momentum),
                           ('next_omega', omega, spin), ('next_quat', quat, advanced)):
        output = cx.binary('copy', old)
        for col in range(old.shape[1]):
            cx.issue('copy_if', output.cols(col), new.cols(col), active)
        cx.fields[name] = output
        cx.release(new)
    cx.release(active)


def build(nedge=1, G=1):
    if type(nedge) is not int or nedge < 1:
        raise ValueError('expected positive section count')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (4, 3, 3, 1, 6, 6, 6, 1), strict=True):
        cx.fields[name] = cx.temp(nedge, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(quat, omega, inertia, dt, endpoint_torque, offset, force, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (quat, omega, inertia, dt, endpoint_torque, offset, force, fixed)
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
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 7 + (np.int32,))


def _pack(quat, omega, inertia, dt, endpoint_torque=0, offset=0, force=0, fixed=False):
    if quat.ndim != 3 or quat.shape[-1] != 4 or quat.dtype != np.float32:
        raise ValueError('expected float32 quat of shape (nenv, nedge, 4)')
    shape = quat.shape[:2]

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (*shape, *tail))

    omega, inertia, dt = field(omega, 3), field(inertia, 3), field(dt)
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    if any(not 0 < value < np.inf for value in inertia.flat):
        raise ValueError('expected finite positive principal moments')
    if any(not 0 <= value < np.inf for value in dt.flat):
        raise ValueError('expected finite nonnegative timestep')
    if any(not -np.inf < value < np.inf for value in quat.flat) or any(not any(row) for row in quat.reshape(-1, 4)):
        raise ValueError('expected nonzero finite quaternion norm')
    outputs = [np.empty((*shape, 3, 3), np.float32), *(np.empty_like(omega) for _ in range(4)),
               np.zeros((shape[0], 3), np.float32), np.empty_like(omega), np.empty_like(omega), np.empty_like(quat)]
    return _CableData(shape[0], quat.dtype, quat, omega, inertia, dt, field(endpoint_torque, 2, 3),
                      field(offset, 2, 3), field(force, 2, 3), fixed, *outputs)


def run(quat, omega, inertia, dt, endpoint_torque=0, offset=0, force=0, fixed=False):
    data = _pack(quat, omega, inertia, dt, endpoint_torque, offset, force, fixed)
    result = build(quat.shape[1]).simulate(data) if quat.size else data
    return CableSectionMotion(*(getattr(result, name) for name in BINDING.writes))
