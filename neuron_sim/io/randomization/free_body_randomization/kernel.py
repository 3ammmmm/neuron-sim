"""Runtime free-joint resets from env_random_stream unit samples, in the reference's component order."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('free_body_randomization',
                  ('qpos', 'qvel', 'qpos0', 'qvel0', 'samples', 'low', 'high', 'enabled', 'reset', 'restore', 'counts'),
                  ('qpos', 'qvel', 'next_counts', 'committed', 'bad'))
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


def bind(qpos, qvel, *, qpos0, qvel0, jnt_qposadr, jnt_dofadr, counts, samples=None, ranges=None,
         enabled=None, reset=True, restore=False):
    """Pack shared or batched baselines, (E,J,4,3) samples and boolean (E,J) selection.

    A row mask may also be (E,). Restore needs no samples or intervals. Counts
    travel as four little-endian 16-bit digits in int32 lanes, never as floats.
    """
    nenv, nq = qpos.shape
    nv = qvel.shape[1]
    joints = len(jnt_qposadr)
    if not joints or qvel.shape != (nenv, nv) or counts.shape != (nenv, joints) or counts.dtype != np.uint64:
        raise ValueError('expected matching states and uint64 (E,J) counts')
    addresses = {}
    for name, starts, size, width in (('jnt_qposadr', jnt_qposadr, nq, 7), ('jnt_dofadr', jnt_dofadr, nv, 6)):
        starts = np.asarray(starts)
        if starts.shape != (joints,) or starts.dtype.kind not in 'iu':
            raise ValueError('expected one integer address per free joint')
        columns = {int(start) + index for start in starts for index in range(width)}
        if min(columns) < 0 or max(columns) >= size or len(columns) != joints * width:
            raise ValueError('overlapping or out-of-bounds free joints')
        addresses[name] = starts
    model = Model(Option(), dict(nq=nq, nv=nv), addresses, {}, np.float32)

    def broadcast(value, tail, dtype):
        array = np.asarray(value)
        if array.dtype != dtype:
            raise TypeError(f'expected {dtype}')
        if tail == (joints,) and array.shape == (nenv,):
            array = array[:, None]
        elif array.shape not in (tail, (nenv, *tail)) and not (dtype is bool and array.ndim == 0):
            raise ValueError(f'expected shape {tail} with optional environment axis')
        return np.broadcast_to(array, (nenv, *tail))

    shape = (joints, 4, 3)
    if samples is None or ranges is None:
        if restore is not True:
            raise ValueError('randomization needs samples and ranges')
        samples, ranges = np.zeros(shape, np.float32), np.zeros((*shape, 2), np.float32)
    if qpos.dtype != np.float32 or qvel.dtype != np.float32 or samples.shape not in (shape, (nenv, *shape)):
        raise ValueError('expected float32 states and twelve samples per joint')
    bounds = broadcast(ranges, (*shape, 2), np.float32)
    if not np.isfinite(ranges).all() or (bounds[..., 0] > bounds[..., 1]).any():
        raise ValueError('expected finite ordered intervals')
    digits = np.ascontiguousarray(counts).view('<u2').reshape(nenv, joints, 4).astype(np.int32)
    data = _Data(nenv, np.float32, qpos, qvel, broadcast(qpos0, (nq,), np.float32),
                 broadcast(qvel0, (nv,), np.float32), broadcast(samples, shape, np.float32),
                 bounds[..., 0], bounds[..., 1], broadcast(True if enabled is None else enabled, shape, bool),
                 broadcast(reset, (joints,), bool), broadcast(restore, (joints,), bool), digits,
                 np.empty_like(digits), np.empty((nenv, joints), bool), np.empty(nenv, bool))
    return model, data


def unpack(data):
    counts = np.ascontiguousarray(data.next_counts, dtype='<u2').view('<u8')[..., 0]
    return data.qpos, data.qvel, counts, data.committed, data.bad


def free_body_randomization(*args, **kwargs):
    """Return states, uint64 counts, (E,J) commits and (E,) rejected-row flags."""
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return unpack(result)


def _finite(cx, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    finite = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    return finite


def _min_cols(cx, value):
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, value)
    return result


def _baseline(cx, quat):
    magnitude = cx.binary('mask_bits', quat, 0x7fffffff)
    negative = cx.binary('neg', magnitude)
    maximum = _min_cols(cx, negative)
    cx.issue('neg', maximum, maximum)
    valid = cx.binary('greater', maximum, cx.binary('fill', maximum, 0.))
    safe = cx.select(valid, maximum, 1.)
    scaled = emit_div(cx, quat, _math._join(cx, safe, safe, safe, safe))
    return _math._normalize_quat(cx, scaled), valid


def _offsets(cx, fields):
    unit, low, high = (fields[name] for name in ('samples', 'low', 'high'))
    finite = _finite(cx, unit)
    unit = cx.select(finite, unit, 0.)
    valid = _min_cols(cx, cx.select(fields['enabled'], finite, 1.))
    complement = cx.binary('neg', unit)
    cx.issue('offset', complement, complement, 1.)
    value = cx.binary('add', cx.binary('mul', complement, low), cx.binary('mul', unit, high))
    cx.issue('copy_if', value, low, cx.binary('greater', low, value))
    cx.issue('copy_if', value, high, cx.binary('greater', value, high))
    offsets = cx.select(fields['enabled'], value, 0.)
    zero = cx.binary('fill', fields['restore'], 0.)
    cx.issue('copy_if', valid, cx.binary('fill', valid, 1.), fields['restore'])
    for col in range(12):
        cx.issue('copy_if', offsets.cols(col), zero, fields['restore'])
    return offsets, valid


def _advance(cx, counts, committed, restore):
    carry = cx.temp(*committed.shape, nl.int32)
    cx.issue('scale', carry, committed, 12)
    zero = cx.temp(*committed.shape, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('copy_if', carry, zero, restore)
    result = cx.temp(*counts.shape, nl.int32)
    for col in range(4):
        digit = result.cols(col)
        cx.issue('add', digit, counts.cols(col), carry)
        cx.issue('ge', carry, digit, 65536)
        cx.issue('mask_bits', digit, digit, 65535)
    return result


def emit(cx, model):
    """Compute all joint candidates in parallel, then commit each good row atomically."""
    fields = cx.fields
    joints = len(model.jnt_qposadr)
    base = cx.temp(joints, 13)
    for index, (pos, vel) in enumerate(zip(model.jnt_qposadr, model.jnt_dofadr, strict=True)):
        row = base.rows(index, 1)
        cx.issue('copy', row.cols(0, 7), fields['qpos0'].cols(int(pos), 7))
        cx.issue('copy', row.cols(7, 6), fields['qvel0'].cols(int(vel), 6))
    finite = _finite(cx, base)
    base = cx.select(finite, base, 0.)
    quat, valid = _baseline(cx, base.cols(3, 4))
    offsets, samples_valid = _offsets(cx, fields)
    cx.issue('mul', valid, valid, _min_cols(cx, finite))
    cx.issue('mul', valid, valid, samples_valid)
    axis, angle = emit_normalize3(cx, offsets.cols(3, 3))
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, quat, delta))
    stationary = cx.binary('le', angle, 0.)
    for col in range(4):
        cx.issue('copy_if', orientation.cols(col), quat.cols(col), stationary)
    position = cx.binary('add', base.cols(0, 3), _math.emit_rotate(cx, offsets.cols(0, 3), quat))
    linear = cx.binary('add', base.cols(7, 3), _math.emit_rotate(cx, offsets.cols(6, 3), quat))
    spin = cx.binary('add', base.cols(10, 3), offsets.cols(9, 3))
    angular = _math.emit_rotate(cx, spin, _math.emit_quat_inv(cx, delta))
    candidate = _math._join(cx, position, orientation, linear, angular)
    for col in (0, 1, 2, 7, 8, 9, 10, 11, 12):
        cx.issue('copy_if', candidate.cols(col), base.cols(col), fields['restore'])
    cx.issue('mul', valid, valid, _min_cols(cx, _finite(cx, candidate)))
    rejected = cx.binary('lt', valid, 1.)
    cx.issue('mul', rejected, rejected, fields['reset'])
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('fill', bad, bad, 0)
    for index in range(joints):
        cx.issue('copy_if', bad, fields['reset'].rows(index, 1), rejected.rows(index, 1))
    committed = cx.temp(joints, 1, nl.int32)
    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('copy', committed, fields['reset'])
    qpos, qvel = (cx.binary('copy', fields[name]) for name in ('qpos', 'qvel'))
    for index, (pos, vel) in enumerate(zip(model.jnt_qposadr, model.jnt_dofadr, strict=True)):
        bit = committed.rows(index, 1)
        cx.issue('copy_if', bit, zero, bad)
        row = candidate.rows(index, 1)
        for target, start, source, width in ((qpos, pos, 0, 7), (qvel, vel, 7, 6)):
            for col in range(width):
                cx.issue('copy_if', target.cols(int(start) + col), row.cols(source + col), bit)
    return qpos, qvel, _advance(cx, fields['counts'], committed, fields['restore']), committed, bad


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    joints = len(model.jnt_qposadr)
    inputs = [cx.temp(1, width) for width in (model.nq, model.nv) * 2]
    inputs.extend(cx.temp(joints, 12) for _ in range(3))
    inputs.extend(cx.temp(joints, width, nl.int32) for width in (12, 1, 1, 4))
    cx.fields.update(zip(BINDING.reads, inputs, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(qpos, qvel, qpos0, qvel0, samples, low, high, enabled, reset, restore, counts):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (qpos, qvel, qpos0, qvel0, samples, low, high, enabled, reset, restore, counts)
        for index, value in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,) * 4)
