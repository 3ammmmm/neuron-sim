"""Device-side cubic joint snapshots in separate position and tangent coordinates."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.types import Binding, JointType, make_data_class

BINDING = Binding('joint_trajectory_view', ('qpos0', 'qvel0', 'qpos1', 'qvel1', 't0', 't1', 'time', 'active'),
                  ('qpos', 'qvel', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _clock(cx):
    start, end, query, active = (cx.fields[key] for key in BINDING.reads[4:])
    span = cx.binary('sub', end, start)
    finite = cx.binary('lt', cx.binary('abs', span), float('inf'))
    timed = cx.binary('lt', cx.binary('abs', query), float('inf'))
    ordered = cx.binary('greater', end, start)
    good = cx.binary('mul', ordered, cx.binary('mul', finite, timed))
    enabled = cx.binary('ge', active, 1)
    cx.issue('ge', cx.fields['valid'], cx.select(enabled, good, 1.), 1.)
    live = cx.binary('mul', enabled, good)
    before_end = cx.binary('greater', end, query)
    last = cx.binary('mul', live, cx.binary('lt', before_end, 1.))
    inside = cx.binary('mul', live, cx.binary('mul', before_end, cx.binary('greater', query, start)))
    duration = cx.select(inside, span, 1.)
    elapsed = cx.binary('sub', cx.select(inside, query, 0.), cx.select(inside, start, 0.))
    phase = emit_div(cx, elapsed, duration)
    one = cx.binary('fill', phase, 1.)
    rest = cx.binary('sub', one, phase)
    bend = cx.binary('offset', cx.binary('scale', rest, 2.), 1.)
    position = cx.binary('mul', cx.binary('mul', phase), bend)
    tangent = cx.binary('mul', cx.binary('mul', duration, phase), rest)
    slope = emit_div(cx, cx.binary('mul', cx.binary('scale', phase, 6.), rest), duration)
    triple = cx.binary('scale', phase, 3.)
    initial = cx.binary('mul', rest, cx.binary('sub', one, triple))
    final = cx.binary('mul', phase, cx.binary('offset', triple, -2.))
    return inside, last, (position, tangent, phase, rest, slope, initial, final)


def _cubic(cx, weights, delta, start, end):
    position, tangent, phase, rest, slope, initial, final = weights

    def weighted(value, weight):
        return cx.binary('mul_rows', value, weight)

    offset, rate = cx.temp(*delta.shape), cx.temp(*delta.shape)
    for col in range(delta.shape[1]):
        change, left, right = delta.cols(col), start.cols(col), end.cols(col)
        correction = cx.binary('sub', weighted(left, rest), weighted(right, phase))
        cx.issue('add', offset.cols(col), weighted(change, position), weighted(correction, tangent))
        partial = cx.binary('add', weighted(change, slope), weighted(left, initial))
        cx.issue('add', rate.cols(col), partial, weighted(right, final))
    return offset, rate


def _aligned(cx, origin, end):
    relative = _math.emit_quat_mul(cx, _math.emit_quat_inv(cx, origin), end)
    scalar = relative.cols(0)
    dominant = relative.cols(1)
    for col in (2, 3):
        candidate = relative.cols(col)
        larger = cx.binary('greater', cx.binary('abs', candidate), cx.binary('abs', dominant))
        dominant = cx.select(larger, candidate, dominant)
    tie = cx.binary('le', cx.binary('abs', scalar), 0.)
    flip = cx.select(tie, cx.binary('lt', dominant, 0.), cx.binary('lt', scalar, 0.))
    for quat in (relative, end):
        negative = cx.binary('neg', quat)
        for col in range(4):
            cx.issue('copy_if', quat.cols(col), negative.cols(col), flip)
    return relative


def _jacobian(cx, axis, rate, first, factor):
    cross = _math.emit_cross(cx, axis, rate)
    second = cx.binary('sub', cx.binary('fill', factor, 1.), factor)
    partial = _math.emit_scale_add(cx, rate, first, cross)
    return _math.emit_scale_add(cx, partial, second, _math.emit_cross(cx, axis, cross))


def _rotation(cx, weights, origin, relative, left, right):
    axis, sine = emit_normalize3(cx, relative.cols(1, 3))
    cosine = relative.cols(0)
    half = emit_atan2(cx, sine, cosine)
    delta = _math._scale(cx, cx.binary('scale', half, 2.), axis)
    nonzero = cx.binary('ge', sine, 1.e-15)
    cot = cx.binary('mul', cosine, emit_recip_or(cx, sine, nonzero, 0.))
    factor = cx.select(nonzero, cx.binary('mul', half, cot), 1.)
    end_rate = _jacobian(cx, axis, right, half, factor)
    vector, rate = _cubic(cx, weights, delta, left, end_rate)

    axis, angle = emit_normalize3(cx, vector)
    half = cx.binary('scale', angle, .5)
    sine, cosine = emit_sincos(cx, half)
    increment = _math._join(cx, cosine, _math._scale(cx, sine, axis))
    quat = _math.emit_quat_mul(cx, _math._normalize_quat(cx, origin), increment)
    nonzero = cx.binary('ge', half, 1.e-15)
    quotient = cx.binary('mul', sine, emit_recip_or(cx, half, nonzero, 0.))
    sinc = cx.select(nonzero, quotient, 1.)
    first = cx.binary('neg', cx.binary('mul', sine, sinc))
    return quat, _jacobian(cx, axis, rate, first, cx.binary('mul', cosine, sinc))


def _group(cx, addresses, rotation, inside, last, weights):
    def pack(name, index, width, mask):
        tile = cx.temp(len(addresses), width)
        cx.issue('fill', tile, tile, 0.)
        for row, pair in enumerate(addresses):
            for col in range(width):
                cx.issue('copy_if', tile.rows(row, 1).cols(col), cx.fields[name].cols(pair[index] + col), mask)
        return tile

    pos_width, vel_width = (4, 3) if rotation else (1, 1)
    use = cx.binary('add', inside, last)
    origin = pack('qpos0', 0, pos_width, use)
    end = pack('qpos1', 0, pos_width, use)
    left = pack('qvel0', 1, vel_width, inside)
    right = pack('qvel1', 1, vel_width, inside)
    if rotation:
        relative = _aligned(cx, origin, end)
        position, velocity = _rotation(cx, weights, origin, relative, left, right)
    else:
        offset, velocity = _cubic(cx, weights, cx.binary('sub', end, origin), left, right)
        position = cx.binary('add', origin, offset)
    for row, (pos, dof) in enumerate(addresses):
        for col in range(pos_width):
            dest = cx.fields['qpos'].cols(pos + col)
            cx.issue('copy_if', dest, position.rows(row, 1).cols(col), inside)
            cx.issue('copy_if', dest, end.rows(row, 1).cols(col), last)
        for col in range(vel_width):
            dest = cx.fields['qvel'].cols(dof + col)
            cx.issue('copy_if', dest, velocity.rows(row, 1).cols(col), inside)
            cx.issue('copy_if', dest, cx.fields['qvel1'].cols(dof + col), last)


def emit(cx, model, constants=None):
    resident = set(range(len(cx.shapes))) - cx.free
    for name in ('qpos', 'qvel'):
        cx.issue('copy', cx.fields[name], cx.fields[name + '0'])
    inside, last, weights = _clock(cx)
    scalar, angular = [], []
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        pos, dof = int(pos), int(dof)
        if kind == JointType.FREE:
            scalar.extend((pos + col, dof + col) for col in range(3))
            angular.append((pos + 3, dof + 3))
        elif kind == JointType.BALL:
            angular.append((pos, dof))
        else:
            scalar.append((pos, dof))
    for group, rotation in ((scalar, False), (angular, True)):
        if group:
            _group(cx, group, rotation, inside, last, weights)
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(m, G=1):
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: _build(m, G))
    return _build(m, G)


def _build(model, group):
    cx = _conv.Context(group)
    names = BINDING.reads + BINDING.writes
    for name in names:
        width = model.nq if name.startswith('qpos') else model.nv if name.startswith('qvel') else 1
        dtype = nl.int32 if name in ('active', 'valid') else nl.float32
        cx.fields[name] = cx.temp(1, max(1, width), dtype)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = len(names)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(qpos0, qvel0, qpos1, qvel1, t0, t1, time, active):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((qpos0, qvel0, qpos1, qvel1, t0, t1, time, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in range(count, len(names)):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:count], (np.float32,) * 7 + (np.int32,))


def bind(m, qpos0, qvel0, qpos1, qvel1, t0, t1, time, *, active=None):
    states = (qpos0, qvel0, qpos1, qvel1)
    if any(value.dtype != np.float32 for value in states):
        raise TypeError('states must share float32 dtype')
    if qpos0.ndim != 2:
        raise ValueError('expected qpos0 (nenv, nq)')
    nenv = len(qpos0)
    for state, width in zip(states, (m.nq, m.nv) * 2, strict=True):
        if state.shape != (nenv, width):
            raise ValueError('inconsistent state shapes')
    if active is None:
        active = np.ones(nenv, bool)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError('expected boolean active (nenv,)')
    times = [np.broadcast_to(np.asarray(value, np.float32), (nenv,)) for value in (t0, t1, time)]
    frames = [state if state.shape[1] else np.zeros((nenv, 1), np.float32) for state in states]
    return _Data(nenv, np.float32, *frames, *times, active.astype(np.int32), np.empty_like(frames[0]),
                 np.empty_like(frames[1]), np.empty(nenv, np.int32))


def result(m, data):
    if not data.valid.all():
        raise ValueError('active times must be finite with positive finite duration')
    return data.qpos[:, :m.nq], data.qvel[:, :m.nv]


def joint_trajectory_view(m, qpos0, qvel0, qpos1, qvel1, t0, t1, time, *, active=None):
    data = bind(m, qpos0, qvel0, qpos1, qvel1, t0, t1, time, active=active)
    return result(m, build(m).simulate(data))
