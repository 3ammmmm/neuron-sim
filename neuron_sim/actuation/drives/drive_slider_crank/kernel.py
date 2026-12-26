"""Independent offset slider-crank drives with runtime geometry."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_sincos
from neuron_sim.types import Binding, make_data_class


class SliderCrankResult(NamedTuple):
    actuator_length: np.ndarray
    actuator_moment: np.ndarray
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    power: np.ndarray
    work: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    reachable: np.ndarray
    valid: np.ndarray


BINDING = Binding('drive_slider_crank',
                  ('qpos', 'qvel', 'ctrl', 'crank', 'rod', 'offset', 'branch', 'stroke', 'forcerange', 'dt'),
                  SliderCrankResult._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class DriveSpec:
    nu: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, dt):
    qpos, qvel, ctrl = map(np.asarray, (qpos, qvel, ctrl))
    shape = qpos.shape
    if qpos.ndim != 2 or any(value.shape != shape or value.dtype != np.float32 for value in (qpos, qvel, ctrl)):
        raise ValueError('expected matching (nenv, nu) float32 state and control')

    def parameter(value, size=shape):
        return np.broadcast_to(np.asarray(value, dtype=np.float32), size)

    crank, rod, offset, branch = map(parameter, (crank, rod, offset, branch))
    stroke = parameter(stroke, shape + (2,))
    forcerange = parameter(forcerange, shape + (2,))
    dt = parameter(dt, ())
    inputs = (qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, parameter(dt))
    if not all(np.isfinite(value).all() for value in inputs):
        raise ValueError('expected finite inputs')
    if not ((crank > 0).all() and (rod > 0).all() and ((branch == 1) | (branch == -1)).all()):
        raise ValueError('expected positive lengths and branch +/-1')
    if (dt < 0 or not (stroke[..., 0] <= stroke[..., 1]).all()
            or not (forcerange[..., 0] <= 0).all() or not (forcerange[..., 1] >= 0).all()):
        raise ValueError('expected nonnegative dt, ordered stroke and force range containing zero')
    outputs = [np.empty(shape, np.float32 if index < 7 else np.bool_) for index in range(len(BINDING.writes))]
    return DriveSpec(shape[1]), _Data(shape[0], np.float32, *inputs, *outputs)


def emit(cx):
    fields = cx.fields
    angle, speed, ctrl, crank, rod, offset, branch, stroke, bounds, dt = (fields[name] for name in BINDING.reads)
    pin_y, pin_x = emit_sincos(cx, angle)
    cx.issue('mul', pin_x, pin_x, crank)
    cx.issue('mul', pin_y, pin_y, crank)
    gap = cx.binary('sub', offset, pin_y)
    magnitude = cx.binary('abs', gap)
    clearance = cx.binary('sub', rod, magnitude)
    reachable = cx.binary('ge', clearance, 0.)
    valid = cx.binary('greater', rod, magnitude)
    square = cx.binary('add', rod, magnitude)
    cx.issue('mul', square, square, clearance)
    _release(cx, magnitude, clearance)
    safe = cx.select(valid, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', inverse, inverse, branch)
    cx.issue('mul', square, square, inverse)
    cx.issue('mul', gap, gap, pin_x)
    cx.issue('mul', gap, gap, inverse)
    cx.issue('sub', gap, gap, pin_y)
    moment = cx.select(valid, gap, 0.)
    cx.issue('add', pin_x, pin_x, square)
    length = cx.select(reachable, pin_x, 0.)
    _release(cx, square, inverse, gap, pin_x, pin_y)

    def stop(left, right):
        inside = cx.binary('greater', left, right)
        active = cx.binary('le', inside, 0.)
        cx.issue('mul', active, active, reachable)
        cx.release(inside)
        return active

    lower = stop(length, stroke.cols(0))
    upper = stop(stroke.cols(1), length)
    force = cx.select(valid, ctrl, 0.)
    for limit, left, right in ((bounds.cols(0), bounds.cols(0), force), (bounds.cols(1), force, bounds.cols(1))):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', force, limit, outside)
        cx.release(outside)
    zero = cx.binary('fill', force, 0.)
    for mask, left, right in ((lower, zero, force), (upper, force, zero)):
        outward = cx.binary('greater', left, right)
        cx.issue('mul', outward, outward, mask)
        cx.issue('copy_if', force, zero, outward)
        cx.release(outward)
    cx.release(zero)
    velocity = cx.binary('mul', moment, speed)
    torque = cx.binary('mul', moment, force)
    power = cx.binary('mul', force, velocity)
    work = cx.binary('mul', power, dt)
    fields.update(SliderCrankResult(length, moment, velocity, force, torque, power, work,
                                    lower, upper, reachable, valid)._asdict())


def build(m, G=1):
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(m.nu, 2 if name in ('stroke', 'forcerange') else 1)
    emit(cx)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(indices)

    @nki.jit
    def kernel(qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, dt):
        inputs = (qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, dt)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in indices]
        for index in range(len(indices)):
            nisa.dma_copy(dst=outputs[index], src=slots[indices[index]])
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def run(qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, dt):
    spec, data = bind(qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, dt)
    if spec.nu and data.nenv:
        data, _ = _conv.run_segment(spec, data, BINDING.segment)
    return SliderCrankResult(*(getattr(data, name) for name in BINDING.writes))
