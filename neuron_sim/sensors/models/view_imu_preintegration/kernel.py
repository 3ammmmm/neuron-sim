"""Fixed-capacity IMU blocks with independent sensor-frame histories."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_quat_integrate, emit_rotate, emit_scale_add
from neuron_sim.types import Binding


class ImuDelta(NamedTuple):
    quat: np.ndarray
    vel: np.ndarray
    pos: np.ndarray
    elapsed: np.ndarray


BINDING = Binding('view_imu_preintegration',
                  ('time', 'gyro', 'accel', 'gyro_bias', 'accel_bias', 'length', 'reset', *ImuDelta._fields),
                  (*ImuDelta._fields, 'invalid'))


def _put(cx, target, value, mask):
    for col in range(target.shape[1]):
        cx.issue('copy_if', target.cols(col), value.cols(col), mask)


def _finite(cx, value):
    magnitude = cx.binary('abs', value)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    return finite


def emit(cx, time, gyro, accel, gyro_bias, accel_bias, length, reset, quat, vel, pos, elapsed):
    """Return new resident state and a per-environment invalid-prefix flag."""
    keep = cx.binary('lt', reset, 1)
    state = []
    for source in (quat, vel, pos, elapsed):
        target = cx.binary('fill', source, 0.)
        if source is quat:
            cx.issue('fill', target.cols(0), target.cols(0), 1.)
        _put(cx, target, source, keep)
        state.append(target)
    cx.release(keep)
    quat, vel, pos, elapsed = state
    invalid = cx.temp(1, 1, nl.int32)
    cx.issue('fill', invalid, invalid, 0)
    zero = cx.binary('fill', elapsed, 0.)
    for step in range(gyro.shape[0]):
        active = cx.temp(1, 1, nl.int32)
        cx.issue('ge', active, length, step + 1)
        dt = cx.binary('sub', time.rows(step + 1, 1), time.rows(step, 1))
        valid = cx.binary('greater', dt, zero)
        finite = _finite(cx, dt)
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)
        rate = cx.binary('sub', gyro.rows(step, 1), gyro_bias)
        force = cx.binary('sub', accel.rows(step, 1), accel_bias)
        for reading in (rate, force):
            finite = _finite(cx, reading)
            for col in range(3):
                cx.issue('mul', valid, valid, finite.cols(col))
            cx.release(finite)
        bad = cx.binary('lt', valid, 1.)
        cx.issue('mul', bad, bad, active)
        cx.issue('copy_if', invalid, active, bad)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
        cx.release(bad)
        duration = cx.select(active, dt, 0.)
        cx.release(dt)
        safe_rate = cx.binary('fill', rate, 0.)
        safe_force = cx.binary('fill', force, 0.)
        _put(cx, safe_rate, rate, active)
        _put(cx, safe_force, force, active)
        cx.release(rate)
        cx.release(force)
        rotated = emit_rotate(cx, safe_force, quat)
        cx.release(safe_force)
        delta = cx.temp(1, 3)
        for col in range(3):
            cx.issue('mul', delta.cols(col), rotated.cols(col), duration)
        cx.release(rotated)
        midpoint = cx.binary('scale', delta, .5)
        cx.issue('add', midpoint, vel, midpoint)
        next_pos = emit_scale_add(cx, pos, duration, midpoint)
        cx.release(midpoint)
        cx.issue('add', delta, vel, delta)
        next_time = cx.binary('add', elapsed, duration)
        next_quat = emit_quat_integrate(cx, quat, safe_rate, duration)
        for target, updated in zip(state, (next_quat, delta, next_pos, next_time), strict=True):
            _put(cx, target, updated, active)
            cx.release(updated)
        for tile in (active, safe_rate, duration):
            cx.release(tile)
    cx.release(zero)
    return *state, invalid


def build(capacity, G=1):
    if capacity < 1:
        raise ValueError('physical IMU capacity must be positive')
    cx = _conv.Context(G)
    sizes = ((capacity + 1, 1), (capacity, 3), (capacity, 3), (1, 3), (1, 3), (1, 1), (1, 1),
             (1, 4), (1, 3), (1, 3), (1, 1))
    inputs = [cx.temp(*size, nl.int32 if name in ('length', 'reset') else nl.float32)
              for size, name in zip(sizes, BINDING.reads, strict=True)]
    targets = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(time, gyro, accel, gyro_bias, accel_bias, length, reset, quat, vel, pos, elapsed):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (time, gyro, accel, gyro_bias, accel_bias, length, reset, quat, vel, pos, elapsed)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = []
        for target in targets:
            output = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[target])
            outputs.append(output)
        return tuple(outputs)

    cx.instructions['DMA'] = len(inputs) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(types[tile.slot]) for tile in inputs))


def view_imu_preintegration(time, gyro, accel, state=None, *, gyro_bias=None, accel_bias=None,
                            length=None, reset=None, G=1, launch=None) -> ImuDelta:
    """Pack raw float32 samples and launch once per physical batch."""
    if gyro.ndim != 3 or gyro.shape[-1] != 3:
        raise ValueError('expected gyro (N,T,3)')
    nenv, capacity, _ = gyro.shape
    length = np.full(nenv, capacity) if length is None else np.asarray(length)
    reset = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    if (length.shape != (nenv,) or length.dtype.kind not in 'iu'
            or length.min(initial=0) < 0 or length.max(initial=0) > capacity):
        raise ValueError('invalid IMU prefix length')
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError('expected boolean reset (N,)')
    zeros = np.zeros((nenv, 3), np.float32)
    if state is None:
        quat = np.zeros((nenv, 4), np.float32)
        quat[:, 0] = 1
        state = ImuDelta(quat, zeros, zeros, np.zeros(nenv, np.float32))
    ports = SimpleNamespace(nenv=nenv, time=time, gyro=gyro, accel=accel, length=length, reset=reset,
                            gyro_bias=zeros if gyro_bias is None else gyro_bias,
                            accel_bias=zeros if accel_bias is None else accel_bias,
                            quat=state.quat, vel=state.vel, pos=state.pos, elapsed=state.elapsed)
    tails = ((4,), (3,), (3,), ())
    shapes = ((capacity + 1,), (capacity, 3), (capacity, 3), (3,), (3,), (), (), *tails)
    for name, tail in zip(BINDING.reads, shapes, strict=True):
        value = getattr(ports, name)
        if value.shape != (nenv, *tail) or (name not in ('length', 'reset') and value.dtype != np.float32):
            raise ValueError(f'invalid shape or dtype for {name}')
    if not capacity:
        ports.time = np.zeros((nenv, 2), np.float32)
        ports.gyro = ports.accel = zeros[:, None, :]
    kernel = build(max(1, capacity), G)
    result = ImuDelta(*(np.empty((nenv, *tail), np.float32) for tail in tails))
    for batch, args in enumerate(kernel.batches(ports)):
        *outputs, invalid = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        if invalid.any():
            raise ValueError('invalid time interval or corrected IMU reading in active prefix')
        start = batch * 128 * G
        for field, output in zip(result, outputs, strict=True):
            chunk = field[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, *field.shape[1:])[:len(chunk)]
    return result
