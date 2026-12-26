"""Two moving transverse rows per pair, with world-frame rigid-body drift."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, make_data_class


class PointLineResult(NamedTuple):
    anchors: np.ndarray
    frame: np.ndarray
    error: np.ndarray
    row_velocity: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    no_response: np.ndarray


_INPUTS = dict(xpos=(2, 3), xquat=(2, 4), local_anchor=(2, 3), local_axis=(1, 3), velocity=(2, 3),
               omega=(2, 3), inv_inertia=(2, 9), inv_mass=(2, 1), beta=(1, 1), dt=(1, 1), valid=(1, 1))
BINDING = Binding('max_point_line', tuple(_INPUTS), PointLineResult._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _stack(cx, *rows):
    result = cx.temp(len(rows), rows[0].shape[1])
    for index, row in enumerate(rows):
        cx.issue('copy', result.rows(index, 1), row)
    return result


def _difference(cx, pair):
    return cx.binary('sub', pair.rows(1, 1), pair.rows(0, 1))


def _frame(cx, local_axis, quat):
    axis, length = emit_normalize3(cx, local_axis)
    cx.release(length)
    use_y = cx.binary('lt', cx.binary('abs', axis.cols(1)), 0.5)
    candidate = cx.binary('fill', axis, 0.)
    cx.issue('copy', candidate.cols(1), use_y)
    cx.issue('fill', candidate.cols(2), use_y, 1.)
    cx.issue('sub', candidate.cols(2), candidate.cols(2), use_y)
    projection = cx.select(use_y, axis.cols(1), axis.cols(2))
    perpendicular = _math.emit_scale_add(cx, candidate, cx.binary('neg', projection), axis)
    normal, length = emit_normalize3(cx, perpendicular)
    cx.release(length)
    local = _stack(cx, axis, normal, _math.emit_cross(cx, axis, normal))
    return _math.emit_rotate(cx, local, _stack(cx, quat, quat, quat))


def _response(cx, arms, normals, mass, inertia):
    moments = [_math.emit_cross(cx, arms, _stack(cx, normal, normal)) for normal in normals]
    total = cx.binary('add', mass.rows(0, 1), mass.rows(1, 1))
    response = cx.temp(2, 2)
    for row, moment in enumerate(moments):
        weighted = _math.emit_mat_t_vec(cx, inertia, moment)
        for col, other in enumerate(moments):
            angular = _math.emit_dot3(cx, weighted, other)
            rotation = cx.binary('add', angular.rows(0, 1), angular.rows(1, 1))
            linear = _math.emit_dot3(cx, normals[row], normals[col])
            cx.issue('mul', linear, total, linear)
            cx.issue('add', response.rows(row, 1).cols(col), linear, rotation)
            _math._release(cx, angular, rotation, linear)
        cx.release(weighted)
    _math._release(cx, total, *moments)
    return response


def _solve(cx, response, valid, beta, dt, error, rate):
    """For positive trace, lambda_min > r lambda_max iff det > r trace²/(1+r)²."""
    first = response.rows(0, 1).cols(0)
    cross = response.rows(1, 1).cols(0)
    last = response.rows(1, 1).cols(1)
    trace = cx.binary('add', first, last)
    positive = cx.binary('lt', cx.binary('neg', trace), 0.)
    inverse_trace = emit_recip_or(cx, trace, positive, 0.)
    diagonal = cx.binary('mul', cx.binary('mul', first, inverse_trace), last)
    off_diagonal = cx.binary('mul', cx.binary('mul', cross, inverse_trace), cross)
    scaled_det = cx.binary('sub', diagonal, off_diagonal)
    ratio = 2.**-22
    cutoff = cx.binary('scale', trace, ratio / (1 + ratio)**2)
    active = cx.binary('greater', scaled_det, cutoff)
    cx.issue('mul', active, active, positive)
    cx.issue('mul', active, active, cx.binary('copy', valid))
    lower = cx.temp(2, 2)
    for row in range(2):
        for col in range(2):
            entry = lower.rows(row, 1).cols(col)
            cx.issue('fill', entry, entry, float(row == col))
            cx.issue('copy_if', entry, response.rows(row, 1).cols(col), active)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('mul', active, active, cx.binary('lt', failed, 1.))
    gain = cx.binary('mul', beta, emit_recip_or(cx, dt, active, 0.))
    rhs = cx.binary('neg', _math.emit_scale_add(cx, rate, gain, error))
    solution = _stack(cx, rhs.cols(0), rhs.cols(1))
    _chol.emit_solve(cx, lower, inverse, solution)
    _math._release(cx, lower, inverse, failed, gain, rhs)
    return active, _math._join(cx, *(cx.select(active, solution.rows(row, 1), 0.) for row in range(2)))


def _advance(cx, arms, normals, impulse, active):
    fields = cx.fields
    mass, inertia = fields['inv_mass'], fields['inv_inertia']
    push = _math._scale(cx, impulse.cols(0), normals[0])
    push = _math.emit_scale_add(cx, push, impulse.cols(1), normals[1])
    pair = _stack(cx, cx.binary('neg', push), push)
    linear = _math.emit_scale_add(cx, fields['velocity'], mass, pair)
    torque = _math.emit_cross(cx, arms, pair)
    spin = cx.binary('add', fields['omega'], _math.emit_mat_vec(cx, inertia, torque))
    step = _stack(cx, fields['dt'], fields['dt'])
    position = _math.emit_scale_add(cx, fields['xpos'], step, linear)
    axis, speed = emit_normalize3(cx, spin)
    delta = _math.emit_axis_angle_to_quat(cx, axis, cx.binary('mul', step, speed))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, fields['xquat']))
    fixed = cx.temp(2, 1)
    cx.issue('sum_cols', fixed, cx.binary('abs', inertia))
    cx.issue('le', fixed, fixed, 0.)
    cx.issue('mul', fixed, fixed, cx.binary('le', mass, 0.))
    moving = cx.binary('mul', _stack(cx, active, active), cx.binary('lt', fixed, 1.))
    for name, value in (('velocity', linear), ('omega', spin), ('xpos', position), ('xquat', orientation)):
        output = cx.binary('copy', fields[name])
        for col in range(value.shape[1]):
            cx.issue('copy_if', output.cols(col), value.cols(col), moving)
        fields[name] = output


def _release_scratch(cx, borrowed, *keep):
    retained = borrowed | {tile.slot for tile in keep}
    for slot in set(range(len(cx.shapes))) - cx.free - retained:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def emit(cx):
    """Inline into a resident context lowered with _chol.execute_ops."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    offset = _math.emit_rotate(cx, fields['local_anchor'], fields['xquat'])
    anchors = cx.binary('add', fields['xpos'], offset)
    frame = _frame(cx, fields['local_axis'], fields['xquat'].rows(0, 1))
    normals = (frame.rows(1, 1), frame.rows(2, 1))
    point = offset.rows(1, 1)
    arms = _stack(cx, cx.binary('add', _difference(cx, fields['xpos']), point), point)
    speeds = cx.binary('add', fields['velocity'], _math.emit_cross(cx, fields['omega'], arms))
    for name, pair in (('error', anchors), ('row_velocity', speeds)):
        gap = _difference(cx, pair)
        fields[name] = _math._join(cx, *(_math.emit_dot3(cx, normal, gap) for normal in normals))
    response = _response(cx, arms, normals, fields['inv_mass'], fields['inv_inertia'])
    active, impulse = _solve(cx, response, fields['valid'], fields['beta'], fields['dt'],
                             fields['error'], fields['row_velocity'])
    fields.update(anchors=anchors, frame=frame, response=response, impulse=impulse)
    _release_scratch(cx, borrowed, arms, active, anchors, frame, response, impulse,
                     fields['error'], fields['row_velocity'])
    _advance(cx, arms, normals, impulse, active)
    disabled = cx.temp(1, 1, nl.int32)
    cx.issue('copy', disabled, cx.binary('lt', active, 1.))
    fields['no_response'] = disabled
    _release_scratch(cx, borrowed, *(fields[name] for name in BINDING.writes))


def build(m=None, G=1):
    """One runtime pair per environment, independent of model topology."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name, shape in _INPUTS.items():
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(_INPUTS) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(_INPUTS)], (np.float32,) * 10 + (np.int32,))


def _data(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid=True):
    count = len(xpos)
    arrays = (xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass)
    for array, tail in zip(arrays, ((2, 3), (2, 4), (2, 3), (3,), (2, 3), (2, 3), (2, 3, 3), (2,)), strict=True):
        if array.dtype != np.float32 or array.shape != (count, *tail):
            raise ValueError(f'expected float32 array of shape {(count, *tail)}')
    beta = np.broadcast_to(np.asarray(beta, np.float32), (count,))
    dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_ or any(not step > 0 for step in dt[valid]):
        raise ValueError('expected boolean valid and positive active dt')
    if any(not any(axis) for axis in local_axis[valid]):
        raise ValueError('expected a nonzero line axis')
    return _Data(count, np.dtype(np.float32), *arrays, beta, dt, valid, np.empty_like(xpos),
                 np.empty((count, 3, 3), np.float32), np.empty_like(inv_mass), np.empty_like(inv_mass),
                 np.empty((count, 2, 2), np.float32), np.empty_like(inv_mass), np.empty_like(valid))


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid=True):
    data = _data(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
    result = build().simulate(data)
    return PointLineResult(*(getattr(result, name) for name in BINDING.writes))
