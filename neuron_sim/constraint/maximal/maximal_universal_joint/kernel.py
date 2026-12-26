"""Resident four-row projection for a pair of maximal-coordinate bodies."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import _MIN_NONTINY_SUM, emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding(
    'maximal_universal_joint',
    ('xpos', 'xquat', 'local_anchor', 'local_axis', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
     'beta', 'dt', 'valid'),
    ('anchors', 'axes', 'error', 'jacobian', 'relative_velocity', 'bias', 'response', 'impulse',
     'velocity', 'omega', 'no_response'),
)
_INPUTS = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 1), (1, 1), (1, 1))
_EPS = 2.**-23


def _row(tile, index):
    return tile.rows(index, 1)


def _outer(cx, column, row):
    height, width = column.shape[0], row.shape[1]
    result = cx.temp(height, width)
    pitch = cx.shapes[column.slot][-1]
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, result, height, width, width, 1),
                  _chol._pattern(cx, column, height, width, pitch, 0),
                  _chol._pattern(cx, row, height, width, 0, 1))
    return result


def _trace(cx, matrix):
    total = cx.binary('copy', _row(matrix, 0).cols(0))
    for index in range(1, 4):
        cx.issue('add', total, total, _row(matrix, index).cols(index))
    return total


def _largest(cx, matrix):
    """Estimate tr(A**(k+1))/tr(A**k) with k=2**20, rescaling every four squares."""
    power = cx.binary('copy', matrix)
    for stage in range(6):
        trace = _trace(cx, power)
        positive = cx.binary('ge', trace, 2.**-126)
        safe = cx.select(positive, trace, 1.)
        scale = emit_recip(cx, safe)
        cx.release(trace)
        cx.release(positive)
        cx.release(safe)
        for col in range(4):
            part = power.cols(col)
            cx.issue('mul_rows', part, part, scale)
        cx.release(scale)
        if stage == 5:
            break
        for _ in range(4):
            square = _outer(cx, power.cols(0), _row(power, 0))
            for inner in range(1, 4):
                term = _outer(cx, power.cols(inner), _row(power, inner))
                cx.issue('add', square, square, term)
                cx.release(term)
            cx.release(power)
            power = square
    product = cx.binary('mul', matrix, power)
    sums = cx.temp(4, 1)
    cx.issue('sum_cols', sums, product)
    return cx.binary('add', cx.binary('add', _row(sums, 0), _row(sums, 1)),
                     cx.binary('add', _row(sums, 2), _row(sums, 3)))


def _solve(cx, response, enabled, error, relative, beta, dt):
    shift = cx.binary('scale', _largest(cx, response), 4 * _EPS)
    shifted = cx.binary('copy', response)
    for index in range(4):
        pivot = _row(shifted, index).cols(index)
        cx.issue('sub', pivot, pivot, shift)
    _, singular = _chol.emit_factor(cx, shifted)
    active = cx.binary('mul', enabled, cx.binary('lt', singular, 0.5))
    lower = cx.temp(4, 4)
    cx.issue('fill', lower, lower, 0.)
    for index in range(4):
        diagonal = _row(lower, index).cols(index)
        cx.issue('fill', diagonal, diagonal, 1.)
    mask = cx.binary('fill', lower, 1.)
    for col in range(4):
        cx.issue('mul_rows', mask.cols(col), mask.cols(col), active)
    cx.issue('copy_if', lower, response, mask)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('mul', active, active, cx.binary('lt', failed, 0.5))
    gain = emit_div(cx, beta, cx.select(active, dt, 1.))
    bias = cx.binary('mul_rows', error, cx.select(active, gain, 0.))
    rhs = cx.binary('sub', cx.binary('neg', relative), bias)
    rows = cx.binary('mul_rows', cx.binary('fill', rhs, 1.), active)
    impulse = cx.select(rows, rhs, 0.)
    _chol.emit_solve(cx, lower, inverse, impulse)
    return bias, impulse, cx.binary('lt', active, 0.5)


def _rows(cx, arm, normal, inertia, mass):
    jacobian = cx.temp(4, 12)
    weighted = cx.temp(4, 12)
    cx.issue('fill', jacobian, jacobian, 0.)
    for end, sign in enumerate((-1., 1.)):
        linear = jacobian.cols(6 * end, 3)
        angular = jacobian.cols(6 * end + 3, 3)
        for index in range(3):
            element = _row(linear, index).cols(index)
            cx.issue('fill', element, element, sign)
            head, tail = (index + 1) % 3, (index + 2) % 3
            cx.issue('scale', _row(angular, index).cols(head), _row(arm, end).cols(tail), sign)
            cx.issue('scale', _row(angular, index).cols(tail), _row(arm, end).cols(head), -sign)
        cx.issue('scale', _row(angular, 3), normal, -sign)
        for col in range(3):
            cx.issue('mul_rows', weighted.cols(6 * end + col), linear.cols(col), _row(mass, end))
        for index in range(4):
            moment = _math.emit_mat_vec(cx, _row(inertia, end), _row(angular, index))
            cx.issue('copy', _row(weighted, index).cols(6 * end + 3, 3), moment)
            cx.release(moment)
    return jacobian, weighted


def emit(cx, model=None, constants=None):
    resident = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    arm = _math.emit_rotate(cx, fields['local_anchor'], fields['xquat'])
    anchors = cx.binary('add', fields['xpos'], arm)
    unit, length = emit_normalize3(cx, fields['local_axis'])
    cx.release(length)
    squared = _math.emit_dot3(cx, fields['local_axis'], fields['local_axis'])
    axes = _math.emit_rotate(cx, unit, fields['xquat'])
    first, second = _row(axes, 0), _row(axes, 1)
    normal = _math.emit_cross(cx, first, second)
    error = cx.temp(4, 1)
    for col in range(3):
        cx.issue('sub', _row(error, col), _row(anchors, 1).cols(col), _row(anchors, 0).cols(col))
    cx.issue('copy', _row(error, 3), _math.emit_dot3(cx, first, second))
    enabled = cx.binary('greater', _math.emit_dot3(cx, normal, normal), cx.binary('fill', fields['dt'], _EPS))
    cx.issue('mul', enabled, enabled, fields['valid'])
    for end in range(2):
        cx.issue('mul', enabled, enabled, cx.binary('ge', _row(squared, end), _MIN_NONTINY_SUM))
    jacobian, weighted = _rows(cx, arm, normal, fields['inv_inertia'], fields['inv_mass'])
    twist = cx.temp(1, 12)
    for end in range(2):
        for offset, name in ((0, 'velocity'), (3, 'omega')):
            cx.issue('copy', twist.cols(6 * end + offset, 3), _row(fields[name], end))
    relative, response = cx.temp(4, 1), cx.temp(4, 4)
    for index in range(5):
        vector = twist if index == 4 else _row(weighted, index)
        product = cx.binary('mul_rows', jacobian, vector)
        cx.issue('sum_cols', relative if index == 4 else response.cols(index), product)
        cx.release(product)
    bias, impulse, disabled = _solve(cx, response, enabled, error, relative, fields['beta'], fields['dt'])
    delta = _outer(cx, _row(impulse, 0), _row(weighted, 0))
    for index in range(1, 4):
        term = _outer(cx, _row(impulse, index), _row(weighted, index))
        cx.issue('add', delta, delta, term)
        cx.release(term)
    updated = cx.binary('add', twist, delta)
    velocity, omega = cx.temp(2, 3), cx.temp(2, 3)
    for end in range(2):
        cx.issue('copy', _row(velocity, end), updated.cols(end * 6, 3))
        cx.issue('copy', _row(omega, end), updated.cols(end * 6 + 3, 3))
    results = (anchors, axes, error, jacobian, relative, bias, response, impulse, velocity, omega, disabled)
    fields.update(zip(BINDING.writes, results, strict=True))
    for slot in set(range(len(cx.shapes))) - cx.free - resident - {tile.slot for tile in results}:
        height, width = cx.shapes[slot][-2:]
        cx.release(_conv.Tile(slot, 0, height, 0, width))


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads, _INPUTS, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(_INPUTS) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        args = (xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            field = nl.ndarray(shapes[index], dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(_INPUTS)], (np.float32,) * 10 + (np.int32,))
