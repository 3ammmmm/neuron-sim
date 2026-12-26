"""World-frame free motion on independent [partition, group, body, component] lanes."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_free_motion',
                  ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'body_inertia', 'force', 'torque',
                   'gravity', 'dt', 'fixed', 'kinematic'),
                  ('inertia', 'inv_inertia', 'inv_mass', 'velocity', 'omega', 'xpos', 'xquat'))


def _inverse(cx, world, active, result):
    """Gauss-Jordan on SPD matrices; process all bodies together, without pivoting."""
    work = cx.binary('fill', world, 0.)
    for col in range(9):
        cx.issue('copy_if', work.cols(col), world.cols(col), active)
    cx.issue('fill', result, result, 0.)
    for axis in range(3):
        cx.issue('copy', result.cols(4 * axis), active)
    for axis in range(3):
        inverse = emit_recip_or(cx, work.cols(4 * axis), active, 0.)
        for matrix, start in ((result, 0), (work, axis + 1)):
            for col in range(start, 3):
                pivot = matrix.cols(3 * axis + col)
                cx.issue('mul', pivot, pivot, inverse)
        cx.release(inverse)
        for row in range(3):
            if row == axis:
                continue
            factor = work.cols(3 * row + axis)
            for matrix, start in ((result, 0), (work, axis + 1)):
                for col in range(start, 3):
                    term = cx.binary('mul', factor, matrix.cols(3 * axis + col))
                    target = matrix.cols(3 * row + col)
                    cx.issue('sub', target, target, term)
                    cx.release(term)
    cx.release(work)


def _update(cx, state, value, active):
    for col in range(state.shape[1]):
        cx.issue('copy_if', state.cols(col), value.cols(col), active)
    cx.release(value)


def emit(cx, model, constants):
    fields = cx.fields
    mass, quat, omega = fields['mass'], fields['xquat'], fields['omega']
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    for flag in ('fixed', 'kinematic'):
        cx.issue('copy_if', active, zero, fields[flag])
    cx.release(zero)
    inv_mass = emit_recip_or(cx, mass, active, 0.)
    cx.issue('copy', fields['inv_mass'], inv_mass)
    gravity = cx.binary('fill', fields['force'], 1.)
    cx.issue('mul_rows', gravity, gravity, fields['gravity'])
    acceleration = _math.emit_scale_add(cx, gravity, inv_mass, fields['force'])
    _math._release(cx, inv_mass, gravity)
    step = cx.binary('fill', mass, 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    linear = _math.emit_scale_add(cx, fields['velocity'], step, acceleration)
    cx.release(acceleration)
    position = _math.emit_scale_add(cx, fields['xpos'], step, linear)
    _update(cx, fields['velocity'], linear, active)
    _update(cx, fields['xpos'], position, active)

    rotation = _math.emit_quat_to_mat(cx, quat)
    rotated = _math.emit_mat_mat(cx, rotation, fields['body_inertia'])
    transpose = _math.emit_mat_t(cx, rotation)
    cx.release(rotation)
    world = _math.emit_mat_mat(cx, rotated, transpose)
    fields['inertia'] = world
    _math._release(cx, rotated, transpose)
    _inverse(cx, world, active, fields['inv_inertia'])
    momentum = _math.emit_mat_vec(cx, world, omega)
    gyro = _math.emit_cross(cx, omega, momentum)
    cx.release(momentum)
    net = cx.binary('sub', fields['torque'], gyro)
    cx.release(gyro)
    alpha = _math.emit_mat_vec(cx, fields['inv_inertia'], net)
    cx.release(net)
    spin = _math.emit_scale_add(cx, omega, step, alpha)
    cx.release(alpha)
    axis, speed = emit_normalize3(cx, spin)
    _update(cx, omega, spin, active)
    angle = cx.binary('mul', step, speed)
    _math._release(cx, step, speed)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    _math._release(cx, axis, angle)
    product = _math.emit_quat_mul(cx, delta, quat)
    cx.release(delta)
    orientation = _math._normalize_quat(cx, product)
    cx.release(product)
    _update(cx, quat, orientation, active)
    cx.release(active)


def build(model, G=1):
    """Specialize only the body count. Inputs use expanded per-environment fields."""
    count = model.nbody if hasattr(model, 'nbody') else model
    if count < 1:
        raise ValueError('expected at least one body')
    cx = _conv.Context(G)
    widths = (3, 4, 3, 3, 1, 9, 3, 3, 3, 1, 1, 1)
    for name, width in zip(BINDING.reads, widths, strict=True):
        rows = 1 if name in ('gravity', 'dt') else count
        dtype = nl.int32 if name in ('fixed', 'kinematic') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    cx.fields['inv_inertia'] = cx.temp(count, 9)
    cx.fields['inv_mass'] = cx.temp(count, 1)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def free_motion(xpos, xquat, velocity, omega, mass, body_inertia, force, torque, gravity, dt, fixed, kinematic):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (xpos, xquat, velocity, omega, mass, body_inertia, force, torque, gravity, dt, fixed, kinematic)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        free_motion, shapes[:len(widths)], (np.float32,) * 10 + (np.int32,) * 2)
