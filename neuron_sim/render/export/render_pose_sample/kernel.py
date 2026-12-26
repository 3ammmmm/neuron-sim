"""Sample two external pose commits in current instance order on trn2."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip, prim_trig
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_pose_sample', ('current_id', 'pose', 'previous_id', 'old_pose', 'clocks', 'reset',
                                         'local_pos', 'local_mat', 'scale'),
                  ('world', 'normal', 'instance_id', 'valid', 'history_valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class PoseSpec(NamedTuple):
    current: int
    previous: int


class PoseSample(NamedTuple):
    world: np.ndarray
    normal: np.ndarray
    instance_id: np.ndarray
    valid: np.ndarray
    history_valid: np.ndarray


def _pack(frame, nenv):
    ids = frame.instance_id
    if ids.ndim != 2 or ids.shape[0] != nenv or ids.dtype.kind not in 'iu' or (ids < -1).any():
        raise ValueError('expected integer instance IDs with -1 for empty slots')
    if (ids > np.iinfo(np.int64).max).any():
        raise ValueError('instance ID outside signed 64-bit range')
    for row in ids:
        active = row[row >= 0]
        if len(set(active)) != active.size:
            raise ValueError('duplicate active instance ID')
    if frame.xpos.dtype != np.float32 or frame.xquat.dtype != np.float32:
        raise TypeError('expected float32 poses')
    if frame.xpos.shape != (*ids.shape, 3) or frame.xquat.shape != (*ids.shape, 4):
        raise ValueError('expected per-instance xyz and wxyz')
    words = np.ascontiguousarray(ids, np.int64).view(np.int32).reshape(*ids.shape, 2)
    return words, np.concatenate((frame.xpos, frame.xquat), axis=-1)


def bind(current, previous, display_time, local_pos, local_mat, scale, reset=False):
    """Encode clocks in seconds relative to each environment's previous epoch."""
    shape = current.instance_id.shape
    nenv, count = shape
    ids, pose = _pack(current, nenv)
    old_ids, old_pose = _pack(previous, nenv)
    if not old_ids.shape[1]:
        old_ids = np.full((nenv, 1, 2), -1, np.int32)
        old_pose = np.zeros((nenv, 1, 7), np.float32)
    times = np.stack([np.broadcast_to(np.asarray(value, np.float64), (nenv,))
                      for value in (previous.time, current.time, display_time)], axis=-1)
    if not np.isfinite(times).all():
        raise ValueError('expected finite times')
    clocks = (times - times[:, :1]).astype(np.float32)
    reset = np.broadcast_to(np.asarray(reset, bool), (nenv,))
    offset, local, size = (np.broadcast_to(np.asarray(value, np.float32), (*shape, *tail))
                           for value, tail in ((local_pos, (3,)), (local_mat, (3, 3)), (scale, (3,))))
    if not np.isfinite(size).all():
        raise ValueError('expected finite scale')
    data = _Data(nenv, np.float32, ids, pose, old_ids, old_pose, clocks, reset, offset, local, size,
                 np.empty((*shape, 4, 4), np.float32), np.empty((*shape, 3, 3), np.float32),
                 np.empty_like(ids), np.empty(shape, bool), np.empty(shape, bool))
    return PoseSpec(count, old_ids.shape[1]), data


def _execute(slots, ops):
    for instruction in ops:
        name, target, left, right = instruction
        if name == 'id_xor':
            dst = _conv._view(slots, target)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]),
                               op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif name == 'is_zero':
            nisa.tensor_scalar(dst=_conv._view(slots, target), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif name == 'take_pose':
            dst = _conv._view(slots, target)
            source = _conv._view(slots, left).broadcast(2, dst.shape[2])
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=source, predicate=mask)
        else:
            _conv.execute_ops(slots, (instruction,))


def _match(cx, active, continuous):
    fields = cx.fields
    count = active.shape[0]
    history = cx.binary('fill', active, 0.)
    old = cx.binary('copy', fields['pose'])
    eligible = cx.binary('mul_rows', active, continuous)
    difference = cx.temp(count, 2, nl.int32)
    equal = cx.temp(count, 2)
    for slot in range(fields['previous_id'].shape[0]):
        source = fields['previous_id'].rows(slot, 1)
        cx.ops.append(('id_xor', difference.ref(), fields['current_id'].ref(), source.ref()))
        cx.ops.append(('is_zero', equal.ref(), difference.ref(), None))
        cx.instructions['Vector'] += 2
        match = cx.binary('mul', equal.cols(0), equal.cols(1))
        cx.issue('mul', match, match, eligible)
        cx.issue('add', history, history, match)
        cx.ops.append(('take_pose', old.ref(), fields['old_pose'].rows(slot, 1).ref(), match.ref()))
        cx.instructions['Vector'] += 1
        cx.release(match)
    _math._release(cx, difference, equal, eligible)
    return history, old


def _dominant_negative(cx, quat):
    dominant = cx.binary('copy', quat.cols(0))
    magnitude = cx.binary('abs', quat)
    for col in range(1, 4):
        larger = cx.binary('greater', magnitude.cols(col), magnitude.cols(0))
        cx.issue('copy_if', dominant, quat.cols(col), larger)
        cx.issue('copy_if', magnitude.cols(0), magnitude.cols(col), larger)
        cx.release(larger)
    sign = cx.binary('lt', dominant, 0.)
    _math._release(cx, dominant, magnitude)
    return sign


def _blend(cx, start, stop, left, right):
    result = _math._scale(cx, left, start)
    term = _math._scale(cx, right, stop)
    cx.issue('add', result, result, term)
    cx.release(term)
    return result


def _slerp(cx, start, stop, left, right):
    start, stop = (_math._normalize_quat(cx, quat) for quat in (start, stop))
    dot = cx.temp(start.shape[0], 1)
    _math._products(cx, dot, ((start.cols(col), stop.cols(col)) for col in range(4)))
    magnitude = cx.binary('abs', dot)
    first, last = _dominant_negative(cx, start), _dominant_negative(cx, stop)
    opposite = cx.binary('sub', first, last)
    tied = cx.binary('le', magnitude, 0.)
    flip = cx.binary('lt', dot, 0.)
    cx.issue('copy_if', flip, opposite, tied)
    _math._release(cx, first, last, opposite, tied, dot)
    angle = prim_trig.emit_acos(cx, magnitude)
    cx.release(magnitude)
    coincident = cx.binary('le', angle, 0.)
    weights = []
    for weight in (left, right):
        phase = cx.binary('mul', angle, weight)
        sine = cx.binary('sin', phase)
        cx.release(phase)
        cx.issue('copy_if', sine, weight, coincident)
        weights.append(sine)
    negative = cx.binary('neg', weights[1])
    cx.issue('copy_if', weights[1], negative, flip)
    _math._release(cx, angle, coincident, negative, flip)
    blended = _blend(cx, start, stop, *weights)
    _math._release(cx, *weights)
    result = _math._normalize_quat(cx, blended)
    cx.release(blended)
    for endpoint, weight in ((start, right), (stop, left)):
        exact = cx.binary('le', weight, 0.)
        for col in range(4):
            cx.issue('copy_if', result.cols(col), endpoint.cols(col), exact)
        _math._release(cx, exact, endpoint)
    return result


def emit(cx):
    """Match previous slots across all current rows, then compose per-row transforms."""
    fields = cx.fields
    clocks = fields['clocks']
    duration = cx.binary('sub', clocks.cols(1), clocks.cols(0))
    elapsed = cx.binary('sub', clocks.cols(2), clocks.cols(0))
    zero = cx.binary('fill', elapsed, 0.)
    increasing = cx.binary('greater', duration, zero)
    retained = cx.binary('le', fields['reset'], 0)
    continuous = cx.binary('mul', increasing, retained)
    safe = cx.select(continuous, duration, 1.)
    ratio = prim_recip.emit_div(cx, elapsed, safe)
    after = cx.binary('greater', elapsed, zero)
    before = cx.binary('greater', duration, elapsed)
    positive = cx.select(after, ratio, 0.)
    fraction = cx.select(before, positive, 1.)
    _math._release(cx, increasing, retained, safe, ratio, after, before, positive, zero, elapsed, duration)
    active = cx.binary('ge', fields['current_id'].cols(1), 0)
    history, old = _match(cx, active, continuous)
    cx.issue('copy', fields['history_valid'], history)
    weighted = cx.binary('mul_rows', history, fraction)
    right = cx.select(history, weighted, 1.)
    _math._release(cx, history, weighted, fraction, continuous)
    left = cx.binary('neg', right)
    cx.issue('offset', left, left, 1.)
    pose = fields['pose']
    pos = _blend(cx, old.cols(0, 3), pose.cols(0, 3), left, right)
    quat = _slerp(cx, old.cols(3, 4), pose.cols(3, 4), left, right)
    _math._release(cx, old, left, right)
    rotation = _math.emit_quat_to_mat(cx, quat)
    cx.release(quat)
    linear = _math.emit_mat_mat(cx, rotation, fields['local_mat'])
    translation = _math.emit_mat_vec(cx, rotation, fields['local_pos'])
    cx.issue('add', translation, pos, translation)
    _math._release(cx, pos, rotation)
    size = fields['scale']
    minimum = cx.temp(size.shape[0], 1)
    magnitude = cx.binary('abs', size)
    cx.issue('min_cols', minimum, magnitude)
    zero = cx.binary('fill', active, 0.)
    valid = cx.binary('greater', minimum, zero)
    cx.issue('mul', valid, valid, active)
    _math._release(cx, magnitude, minimum, zero)
    cx.issue('copy', fields['valid'], valid)
    world, normal = fields['world'], fields['normal']
    for matrix in (world, normal):
        cx.issue('fill', matrix, matrix, 0.)
    cx.issue('copy', world.cols(15), active)
    for col in range(3):
        cx.issue('copy_if', world.cols(4 * col + 3), translation.cols(col), active)
        inverse = prim_recip.emit_recip_or(cx, size.cols(col), valid, 0.)
        for row in range(3):
            value = linear.cols(3 * row + col)
            scaled = cx.binary('mul', value, size.cols(col))
            cx.issue('copy_if', world.cols(4 * row + col), scaled, active)
            cx.issue('mul', scaled, value, inverse)
            cx.issue('copy_if', normal.cols(3 * row + col), scaled, valid)
            cx.release(scaled)
        cx.release(inverse)
    _math._release(cx, active, valid, linear, translation)


def build(m: PoseSpec, G=1):
    count, previous = m
    if min(m) < 1:
        raise ValueError('physical tiles require nonempty capacities')
    cx = _conv.Context(G)
    shapes = ((count, 2), (count, 7), (previous, 2), (previous, 7), (1, 3), (1, 1), (count, 3), (count, 9),
              (count, 3), (count, 16), (count, 9), (count, 1), (count, 1))
    names = BINDING.reads + ('world', 'normal', 'valid', 'history_valid')
    integers = ('current_id', 'previous_id', 'reset', 'valid', 'history_valid')
    for name, shape in zip(names, shapes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    cx.fields['instance_id'] = cx.fields['current_id']
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    cx.instructions['DMA'] = len(inputs) + len(targets)

    @nki.jit
    def kernel(current_id, pose, previous_id, old_pose, clocks, reset, local_pos, local_mat, scale):
        args = (current_id, pose, previous_id, old_pose, clocks, reset, local_pos, local_mat, scale)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def render_pose_sample(current, previous, display_time, local_pos, local_mat, scale, reset=False):
    spec, data = bind(current, previous, display_time, local_pos, local_mat, scale, reset)
    if current.instance_id.size:
        data = build(spec).simulate(data)
    ids = data.instance_id.view(np.int64)[..., 0].astype(current.instance_id.dtype, copy=False)
    return PoseSample(data.world, data.normal, ids, data.valid, data.history_valid)
