"""Asynchronous pose fusion on independent environment partitions."""

from dataclasses import dataclass, field
from numbers import Real
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.chol.kernel import _pattern
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('pose_measurement_update',
                  ('pos', 'quat', 'covariance', 'time', 'meas_pos', 'meas_quat', 'linvel', 'angvel',
                   'meas_time', 'noise', 'max_age', 'valid', 'history_time'),
                  ('pos', 'quat', 'covariance', 'used', 'history_time', 'failed'))
PoseData = make_data_class((*BINDING.reads, 'used', 'failed'))


class PoseUpdate(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    covariance: np.ndarray
    used: np.ndarray
    history_time: np.ndarray
    failed: np.ndarray


@dataclass(frozen=True)
class Layout:
    sources: int
    _kernels: dict = field(default_factory=dict, compare=False, init=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _execute(slots, ops):
    for instruction in ops:
        op, dest, source, _ = instruction
        if op == 'repack':
            nisa.tensor_copy(dst=_chol._ap(slots, dest), src=_chol._ap(slots, source), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, (instruction,))


def _repack(cx, source, rows, cols, row_stride, col_stride):
    result = cx.temp(rows, cols)
    _chol._binary(cx, 'repack', _pattern(cx, result, rows, cols, cols, 1),
                  _pattern(cx, source, rows, cols, row_stride, col_stride), None)
    return result


def _expand(cx, source, rows, cols):
    pitch = cx.shapes[source.slot][-1]
    return _repack(cx, source, rows, cols, pitch if source.shape[0] > 1 else 0, int(source.shape[1] > 1))


def _transpose(cx, matrix):
    rows, cols = matrix.shape
    return _repack(cx, matrix, cols, rows, 1, cols)


def _product(cx, left, right):
    rows, inner = left.shape
    cols = right.shape[1]
    result = cx.temp(rows, cols)
    scratch = cx.temp(cols, inner)
    products = _pattern(cx, scratch, cols, inner, inner, 1)
    for row in range(rows):
        _chol._binary(cx, 'broadcast_mul', products, _pattern(cx, left.rows(row, 1), cols, inner, 0, 1),
                      _pattern(cx, right, cols, inner, 1, cols))
        _chol._binary(cx, 'rhs_sum', _pattern(cx, result.rows(row, 1), cols, 1, 1, 0), products, None)
    cx.release(scratch)
    return result


def _identity(cx, size):
    result = cx.temp(size, size)
    cx.issue('fill', result, result, 0.)
    for index in range(size):
        diag = result.rows(index, 1).cols(index)
        cx.issue('fill', diag, diag, 1.)
    return result


def _finite(cx, value):
    magnitude = cx.binary('abs', value)
    cx.issue('lt', magnitude, magnitude, float('inf'))
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, magnitude)
    cx.release(magnitude)
    return result


def _valid_quat(cx, quat):
    square = cx.binary('mul', quat, quat)
    norm2 = cx.temp(quat.shape[0], 1)
    cx.issue('sum_cols', norm2, square)
    return cx.binary('mul', _finite(cx, norm2), cx.binary('ge', norm2, 1.e-30))


def _rotation_error(cx, base, predicted):
    inverse = _math.emit_quat_inv(cx, base)
    relative = _math.emit_quat_mul(cx, _expand(cx, inverse, *predicted.shape), predicted)
    pivot = cx.binary('copy', relative.cols(3))
    for col in (2, 1, 0):
        component = relative.cols(col)
        magnitude = cx.binary('abs', component)
        nonzero = cx.binary('greater', magnitude, cx.binary('fill', magnitude, 0.))
        cx.issue('copy_if', pivot, component, nonzero)
    flip = cx.binary('lt', pivot, 0.)
    cx.issue('copy_if', relative, cx.binary('neg', relative), _expand(cx, flip, *relative.shape))
    axis, length = emit_normalize3(cx, relative.cols(1, 3))
    angle = emit_atan2(cx, length, relative.cols(0))
    cx.issue('scale', angle, angle, 2.)
    return _math._scale(cx, angle, axis)


def _observations(cx, sources, base):
    fields = cx.fields
    stamp = fields['meas_time']
    age = cx.binary('sub', _expand(cx, fields['time'], sources, 1), stamp)
    fresh = cx.binary('greater', stamp, fields['history_time'])
    limit = _expand(cx, fields['max_age'], sources, 1)
    for mask in (_finite(cx, age), cx.binary('ge', age, 0.),
                 cx.binary('lt', cx.binary('greater', age, limit), 1.)):
        cx.issue('mul', fresh, fresh, mask)
    predicted = _math.emit_scale_add(cx, fields['meas_pos'], age, fields['linvel'])
    rotation = _math.emit_quat_integrate(cx, fields['meas_quat'], fields['angvel'], age)
    position_ok = _finite(cx, predicted)
    rotation_ok = cx.binary('mul', _valid_quat(cx, rotation), _valid_quat(cx, fields['meas_quat']))
    active = _math._join(cx, position_ok, rotation_ok)
    cx.issue('mul', active, active, fields['valid'])
    cx.issue('mul', active, active, _expand(cx, fresh, sources, 2))
    candidates = cx.temp(sources, 1)
    cx.issue('sum_cols', candidates, active)
    cx.issue('ge', candidates, candidates, 1.)
    repeated = _repack(cx, active, sources * 2, 3, 1, 0)
    mask = _repack(cx, repeated, sources * 6, 1, 1, 0)
    difference = cx.binary('sub', predicted, _expand(cx, fields['pos'], sources, 3))
    errors = _math._join(cx, difference, _rotation_error(cx, base, rotation))
    residual = cx.select(mask, _repack(cx, errors, sources * 6, 1, 1, 0), 0.)
    return candidates, mask, residual


def _all(cx, column):
    result = cx.temp(1, 1)
    cx.issue('min_cols', result, _transpose(cx, column))
    return result


def _factor(cx, matrix, ok):
    asymmetric = cx.binary('greater', matrix, _transpose(cx, matrix))
    cx.issue('lt', asymmetric, asymmetric, 1.)
    rows = cx.temp(matrix.shape[0], 1)
    cx.issue('min_cols', rows, asymmetric)
    cx.release(asymmetric)
    lower = cx.binary('copy', matrix)
    inverse, failed = _chol.emit_factor(cx, lower)
    for mask in (_all(cx, rows), _all(cx, _finite(cx, matrix)), _all(cx, _finite(cx, lower)),
                 cx.binary('lt', failed, 1.)):
        cx.issue('mul', ok, ok, mask)
    return lower, inverse


def _solve(cx, mask, residual, ok):
    prior = cx.fields['covariance']
    size = mask.shape[0]
    identity = _identity(cx, 6)
    design = cx.temp(size, 6)
    for start in range(0, size, 6):
        cx.issue('copy', design.rows(start, 6), identity)
    cx.issue('mul', design, design, _expand(cx, mask, size, 6))
    pairs = _expand(cx, mask, size, size)
    cx.issue('mul_rows', pairs, pairs, _transpose(cx, mask))
    selected = _identity(cx, size)
    cx.issue('copy_if', selected, cx.fields['noise'], pairs)
    cx.release(pairs)
    for matrix in (prior, selected):
        lower, inverse = _factor(cx, matrix, ok)
        _math._release(cx, lower, inverse)
    cross = _product(cx, design, prior)
    innovation = _product(cx, cross, _transpose(cx, design))
    cx.issue('add', innovation, innovation, selected)
    lower, inverse = _factor(cx, innovation, ok)
    cx.release(innovation)
    gain_t = _chol.emit_solve(cx, lower, inverse, cross)
    _math._release(cx, lower, inverse)
    gain = _transpose(cx, gain_t)
    delta = _transpose(cx, _product(cx, gain, residual))
    remaining = cx.binary('sub', identity, _product(cx, gain, design))
    first = _product(cx, _product(cx, remaining, prior), _transpose(cx, remaining))
    second = _product(cx, _product(cx, gain, selected), gain_t)
    posterior = cx.binary('add', first, second)
    cx.issue('add', posterior, posterior, _transpose(cx, posterior))
    cx.issue('scale', posterior, posterior, .5)
    return delta, posterior


def emit(cx, model):
    fields = cx.fields
    base = _math._normalize_quat(cx, fields['quat'])
    candidates, mask, residual = _observations(cx, model.sources, base)
    ok = _valid_quat(cx, fields['quat'])
    delta, posterior = _solve(cx, mask, residual, ok)
    position = cx.binary('add', fields['pos'], delta.cols(0, 3))
    orientation = _math.emit_quat_integrate(cx, base, delta.cols(3, 3), cx.binary('fill', ok, 1.))
    for flag in (_finite(cx, position), _valid_quat(cx, orientation), _all(cx, _finite(cx, posterior))):
        cx.issue('mul', ok, ok, flag)
    any_source = cx.temp(1, 1)
    cx.issue('sum_cols', any_source, _transpose(cx, candidates))
    cx.issue('ge', any_source, any_source, 1.)
    commit = cx.binary('mul', any_source, ok)
    fields['failed'] = cx.binary('sub', any_source, commit)
    fields['used'] = cx.binary('mul', candidates, _expand(cx, commit, model.sources, 1))
    fields['history_time'] = cx.select(fields['used'], fields['meas_time'], fields['history_time'])
    for name, value in (('pos', position), ('quat', orientation), ('covariance', posterior)):
        fields[name] = cx.select(_expand(cx, commit, *value.shape), value, fields[name])


def build(m, G=1):
    sources = m.sources
    size = 6 * sources
    cx = _conv.Context(G)
    inputs = ((1, 3), (1, 4), (6, 6), (1, 1), (sources, 3), (sources, 4), (sources, 3), (sources, 3),
              (sources, 1), (size, size), (1, 1), (sources, 2), (sources, 1))
    for name, shape in zip(BINDING.reads, inputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
    cx.fields['valid'] = cx.binary('copy', cx.fields['valid'])
    emit(cx, m)
    for name in ('used', 'failed'):
        flag = cx.temp(*cx.fields[name].shape, nl.int32)
        cx.issue('copy', flag, cx.fields[name])
        cx.fields[name] = flag
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, quat, covariance, time, meas_pos, meas_quat, linvel, angvel, meas_time, noise,
               max_age, valid, history_time):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((pos, quat, covariance, time, meas_pos, meas_quat, linvel, angvel,
                                        meas_time, noise, max_age, valid, history_time)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def prepare(pos, quat, covariance, time, meas_pos, meas_quat, linvel, angvel, meas_time, noise,
            *, max_age, valid=None, history_time=None):
    envs, sources = meas_time.shape
    if not isinstance(max_age, Real) or not max_age >= 0:
        raise ValueError('expected nonnegative scalar max_age')
    if valid is None:
        valid = np.ones((envs, sources, 2), bool)
    if history_time is None:
        history_time = np.full_like(meas_time, -np.inf)
    if valid.shape != (envs, sources, 2) or valid.dtype != bool:
        raise ValueError('expected boolean valid[E,S,2]')
    for array, tail in ((pos, (3,)), (quat, (4,)), (covariance, (6, 6)), (time, ()),
                        (meas_pos, (sources, 3)), (meas_quat, (sources, 4)), (linvel, (sources, 3)),
                        (angvel, (sources, 3)), (history_time, (sources,)), (meas_time, (sources,)),
                        (noise, (6 * sources, 6 * sources))):
        if array.shape != (envs, *tail) or array.dtype != np.float32:
            raise ValueError(f'expected float32 array of shape {(envs, *tail)}')
    data = PoseData(envs, np.float32, pos, quat, covariance, time, meas_pos, meas_quat, linvel, angvel,
                    meas_time, noise, np.full(envs, max_age, np.float32), valid, history_time,
                    np.zeros_like(meas_time, bool), np.zeros(envs, bool))
    return Layout(sources), data


def pose_measurement_update(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    if model.sources:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return PoseUpdate(*(getattr(data, name) for name in BINDING.writes))
