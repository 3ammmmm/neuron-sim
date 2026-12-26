"""Moving-frame loads on resident body rows, including relative spin."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding


class NoninertialFrameLoad(NamedTuple):
    translation: np.ndarray
    centrifugal: np.ndarray
    coriolis: np.ndarray
    euler: np.ndarray
    force: np.ndarray
    moment: np.ndarray


BINDING = Binding('noninertial_frame_load', (
    'position', 'velocity', 'body_mass', 'body_inertia', 'acceleration', 'omega', 'alpha',
    'angular_velocity', 'moment_origin', 'frame_to_world', 'selected',
), NoninertialFrameLoad._fields)


def emit(cx, position, velocity, mass, inertia, acceleration, omega, alpha, spin, origin, rotation, selected):
    """Borrow input tiles and return six owned tiles. Frame fields have one row."""
    bodies = position.shape[0]

    def expand(frame):
        rows = cx.temp(bodies, frame.shape[1])
        cx.issue('fill', rows, rows, 1.)
        cx.issue('mul_rows', rows, rows, frame)
        return rows

    axes = expand(rotation)
    angular = expand(omega)
    arm = cx.binary('sub', position, origin)
    negative_mass = cx.binary('neg', mass)
    mask = cx.temp(bodies, 3, nl.int32)
    for col in range(3):
        cx.issue('copy', mask.cols(col), selected)

    def wrench(accel, couple=None, factor=1.):
        force = _math._scale(cx, negative_mass, accel)
        cx.release(accel)
        if factor != 1.:
            cx.issue('scale', force, force, factor)
        moment = _math.emit_cross(cx, arm, force)
        if couple is not None:
            cx.issue('add', moment, moment, couple)
            cx.release(couple)
        result = cx.temp(bodies, 6)
        cx.issue('fill', result, result, 0.)
        for offset, vector in ((0, force), (3, moment)):
            world = _math.emit_mat_vec(cx, axes, vector)
            cx.issue('copy_if', result.cols(offset, 3), world, mask)
            _math._release(cx, vector, world)
        return result

    translation = wrench(expand(acceleration))
    momentum = _math.emit_mat_vec(cx, inertia, angular)
    orbital = _math.emit_cross(cx, angular, position)
    torque = _math.emit_cross(cx, angular, momentum)
    cx.issue('neg', torque, torque)
    centrifugal = wrench(_math.emit_cross(cx, angular, orbital), torque)
    cx.release(orbital)

    trace = cx.binary('add', inertia.cols(0), inertia.cols(4))
    cx.issue('add', trace, trace, inertia.cols(8))
    cx.issue('scale', trace, trace, .5)
    second = _math._scale(cx, trace, angular)
    cx.issue('sub', second, second, momentum)
    torque = _math.emit_cross(cx, spin, second)
    cx.issue('scale', torque, torque, 2.)
    _math._release(cx, trace, second, momentum)
    coriolis = wrench(_math.emit_cross(cx, angular, velocity), torque, 2.)
    cx.release(angular)

    derivative = expand(alpha)
    torque = _math.emit_mat_vec(cx, inertia, derivative)
    cx.issue('neg', torque, torque)
    euler = wrench(_math.emit_cross(cx, derivative, position), torque)
    _math._release(cx, derivative, negative_mass, mask, arm, axes)
    total = cx.binary('add', translation, centrifugal)
    cx.issue('add', total, total, coriolis)
    cx.issue('add', total, total, euler)
    force = cx.binary('copy', total.cols(0, 3))
    moment = cx.binary('copy', total.cols(3, 3))
    cx.release(total)
    return NoninertialFrameLoad(translation, centrifugal, coriolis, euler, force, moment)


class LoadKernel(_conv.Kernel):
    def prepare(self, position, velocity, body_mass, body_inertia, acceleration, omega, alpha, *,
                angular_velocity=None, moment_origin=None, selected=True, frame_to_world=None):
        batch = (len(position), self.shapes[0][2])
        if position.shape != (*batch, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching (env, body, 3) states')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        member = np.broadcast_to(selected, batch)
        if member.dtype != np.bool_:
            raise TypeError('selected must be boolean')

        def field(value, shape):
            return np.broadcast_to(np.asarray(value, np.float32), shape)

        frame = (batch[0], 3)
        origin = 0. if moment_origin is None else moment_origin
        if np.ndim(origin) < 3:
            origin = field(origin, frame)[:, None, :]
        rotation = ((1, 0, 0), (0, 1, 0), (0, 0, 1)) if frame_to_world is None else frame_to_world
        return SimpleNamespace(
            nenv=batch[0], position=position, velocity=velocity, selected=member,
            body_mass=field(body_mass, batch), body_inertia=field(body_inertia, (*batch, 3, 3)),
            acceleration=field(acceleration, frame), omega=field(omega, frame), alpha=field(alpha, frame),
            angular_velocity=field(0. if angular_velocity is None else angular_velocity, position.shape),
            moment_origin=field(origin, position.shape), frame_to_world=field(rotation, (*frame, 3)),
        )

    def run(self, *args, **kwargs):
        data = self.prepare(*args, **kwargs)
        batch = data.position.shape[:2]
        result = NoninertialFrameLoad(*(np.empty((*batch, width), np.float32) for width in (6, 6, 6, 6, 3, 3)))
        if batch[1]:
            width = 128 * self.G
            for index, inputs in enumerate(self.batches(data)):
                for dest, output in zip(result, self.simulate_batch(*inputs), strict=True):
                    chunk = dest[index * width:(index + 1) * width]
                    chunk[:] = output.reshape(width, *dest.shape[1:])[:len(chunk)]
        return result


def build(nbody, G=1):
    """Specialize to body count and grouping only, never to membership or state."""
    bodies = getattr(nbody, 'nbody', nbody)
    cx = _conv.Context(G)
    inputs = [cx.temp(bodies, width) for width in (3, 3, 1, 9)]
    inputs.extend(cx.temp(1, 3) for _ in range(3))
    inputs.extend((cx.temp(bodies, 3), cx.temp(bodies, 3), cx.temp(1, 9), cx.temp(bodies, 1, nl.int32)))
    targets = tuple(tile.slot for tile in emit(cx, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(position, velocity, body_mass, body_inertia, acceleration, omega, alpha,
               angular_velocity, moment_origin, frame_to_world, selected):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (position, velocity, body_mass, body_inertia, acceleration, omega, alpha,
                   angular_velocity, moment_origin, frame_to_world, selected)
        for index, src in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=src)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            dest = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            outputs.append(dest)
        return tuple(outputs)

    cx.instructions['DMA'] += len(inputs) + len(targets)
    return LoadKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,))


def noninertial_frame_load(position, velocity, body_mass, body_inertia, acceleration, omega, alpha, *,
                           angular_velocity=None, moment_origin=None, selected=True, frame_to_world=None, G=1):
    if position.ndim != 3:
        raise ValueError('expected position (env, body, 3)')
    return build(position.shape[1], G).run(
        position, velocity, body_mass, body_inertia, acceleration, omega, alpha, angular_velocity=angular_velocity,
        moment_origin=moment_origin, selected=selected, frame_to_world=frame_to_world)
