"""Cylindrical projection on independent pairs of maximal bodies."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('maximal_cylindrical',
                  ('xpos', 'xquat', 'local_anchor', 'local_axis', 'velocity', 'omega', 'inv_inertia',
                   'inv_mass', 'beta', 'dt', 'valid'),
                  ('anchors', 'axes', 'error', 'jacobian', 'relative_velocity', 'bias', 'response',
                   'impulse', 'velocity', 'omega', 'xpos', 'xquat', 'no_response'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
CylindricalResult = namedtuple('CylindricalResult', BINDING.writes)
_INPUTS = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 1), (1, 1), (1, 1))


def bind(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    count = len(xpos)
    bodies = xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass
    for array, shape in zip(bodies, (*_INPUTS[:6], (2, 3, 3), (2,)), strict=True):
        if array.dtype != np.float32 or array.shape != (count, *shape):
            raise ValueError(f'expected float32 body array with shape {(count, *shape)}')
    beta, dt = (np.broadcast_to(np.asarray(value, np.float32), (count,)) for value in (beta, dt))
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_ or (valid & (~np.isfinite(dt) | (dt <= 0))).any():
        raise ValueError('expected boolean valid and finite positive dt for participating pairs')
    shapes = ((2, 3), (2, 3), (4,), (4, 12), (4,), (4,), (4, 4), (4,))
    return _Data(count, np.float32, *bodies, beta, dt, valid,
                 *(np.empty((count, *shape), np.float32) for shape in shapes), np.empty(count, np.bool_))


def _row(tile, index):
    return tile.rows(index, 1)


def _repeat(cx, tile, count):
    result = cx.temp(count, tile.shape[1])
    for index in range(count):
        cx.issue('copy', _row(result, index), tile)
    return result


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no)
    for col in range(yes.shape[1]):
        cx.issue('copy_if', result.cols(col), yes.cols(col), mask)
    return result


def _frame(cx, fields):
    quat, local = fields['xquat'], fields['local_axis']
    finite = cx.temp(2, 1)
    cx.issue('min_cols', finite, cx.binary('lt', cx.binary('abs', local), float('inf')))
    clean = _choose(cx, finite, local, cx.binary('fill', local, 0.))
    unit, length = emit_normalize3(cx, clean)
    axes = _math.emit_rotate(cx, unit, quat)
    aligned = _math.emit_dot3(cx, _row(axes, 0), _row(axes, 1))
    active = cx.binary('greater', aligned, cx.binary('fill', aligned, 2.**-11.5))
    for body in range(2):
        cx.issue('mul', active, active, cx.binary('ge', _row(length, body), 1e-15))
    active = cx.select(fields['valid'], active, 0.)
    axis = _row(unit, 0)
    use_y = cx.binary('lt', cx.binary('abs', axis.cols(1)), .5)
    seed = _math._join(cx, cx.binary('fill', use_y, 0.), use_y, cx.binary('lt', use_y, .5))
    projected = _math._scale(cx, _math.emit_dot3(cx, seed, axis), axis)
    first, _ = emit_normalize3(cx, cx.binary('sub', seed, projected))
    basis = cx.temp(2, 3)
    cx.issue('copy', _row(basis, 0), first)
    cx.issue('copy', _row(basis, 1), _math.emit_cross(cx, axis, first))
    tangent = _math.emit_rotate(cx, basis, _repeat(cx, _row(quat, 0), 2))
    return active, axes, tangent


def _rows(cx, fields, axes, tangent):
    arm = _math.emit_rotate(cx, fields['local_anchor'], fields['xquat'])
    anchors = cx.binary('add', fields['xpos'], arm)
    gap = cx.binary('sub', _row(anchors, 1), _row(anchors, 0))
    axis = _repeat(cx, _row(axes, 1), 2)
    error = cx.temp(4, 1)
    cx.issue('copy', error.rows(0, 2), _math.emit_dot3(cx, _repeat(cx, gap, 2), tangent))
    cx.issue('copy', error.rows(2, 2), _math.emit_dot3(cx, axis, tangent))
    jac = cx.temp(4, 12)
    cx.issue('fill', jac, jac, 0.)
    alignment = _math.emit_cross(cx, axis, tangent)
    weighted = cx.temp(4, 12)
    for body, start in enumerate((0, 6)):
        lever = _row(arm, body)
        if body == 0:
            lever = cx.binary('add', lever, gap)
        angular = _math.emit_cross(cx, _repeat(cx, lever, 2), tangent)
        block = jac.cols(start, 6)
        cx.issue('copy', block.rows(0, 2), _math._join(cx, tangent, angular))
        cx.issue('copy', block.rows(2, 2).cols(3, 3), alignment)
        if body == 0:
            cx.issue('neg', block, block)
        mass = _repeat(cx, _row(fields['inv_mass'], body), 4)
        inertia = _repeat(cx, _row(fields['inv_inertia'], body), 4)
        cx.issue('copy', weighted.cols(start, 3), _math._scale(cx, mass, block.cols(0, 3)))
        cx.issue('copy', weighted.cols(start + 3, 3), _math.emit_mat_vec(cx, inertia, block.cols(3, 3)))
    return anchors, error, jac, weighted


def _gram(cx, left, right):
    """Four independent row dots per broadcast; no cross-environment reduction."""
    result = cx.temp(4, 4)
    scratch = cx.temp(*left.shape)
    for col in range(4):
        cx.issue('mul_rows', scratch, left, _row(right, col))
        cx.issue('sum_cols', result.cols(col), scratch)
    cx.release(scratch)
    return result


def _spectrum_ok(cx, response):
    """Estimate lambda_max by trace(A B)/trace(B), B proportional to A**1024.

    Positive definiteness after the spectral shift tests all four modes,
    including null directions not parallel to any coordinate axis.
    """
    power = cx.binary('copy', response)
    for step in range(11):
        trace = cx.binary('add', _row(power, 0).cols(0), _row(power, 1).cols(1))
        for index in (2, 3):
            cx.issue('add', trace, trace, _row(power, index).cols(index))
        inverse = emit_recip_or(cx, trace, cx.binary('greater', trace, cx.binary('fill', trace, 0.)), 0.)
        _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, power, 4, 4, 4, 1),
                      _chol._pattern(cx, power, 4, 4, 4, 1), _chol._pattern(cx, inverse, 4, 4, 0, 0))
        if step < 10:
            square = _gram(cx, power, power)
            cx.release(power)
            power = square
    products = cx.binary('mul', power, response)
    largest = cx.temp(1, 1)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, largest, 1, 1, 1, 1),
                  _chol._pattern(cx, products, 1, 16, 16, 1), None)
    for index in range(4):
        diagonal = _row(response, index).cols(index)
        cx.issue('copy_if', largest, diagonal, cx.binary('greater', diagonal, largest))
    shift = cx.binary('scale', largest, 2.**-21)
    shifted = cx.binary('copy', response)
    for index in range(4):
        diagonal = _row(shifted, index).cols(index)
        cx.issue('sub', diagonal, diagonal, shift)
    _, failed = _chol.emit_factor(cx, shifted)
    return cx.binary('lt', failed, .5)


def _solve(cx, fields, active, error, jac, weighted):
    twist = _math._join(cx, fields['velocity'], fields['omega'])
    flat = _math._join(cx, _row(twist, 0), _row(twist, 1))
    relative = cx.temp(4, 1)
    cx.issue('sum_cols', relative, cx.binary('mul_rows', jac, flat))
    response = _gram(cx, jac, weighted)
    cx.issue('mul', active, active, _spectrum_ok(cx, response))
    factor = cx.temp(4, 4)
    cx.issue('fill', factor, factor, 0.)
    for index in range(4):
        diagonal = _row(factor, index).cols(index)
        cx.issue('fill', diagonal, diagonal, 1.)
    factor = _choose(cx, _repeat(cx, active, 4), response, factor)
    inverse, failed = _chol.emit_factor(cx, factor)
    cx.issue('mul', active, active, cx.binary('lt', failed, .5))
    mask = _repeat(cx, active, 4)
    gain = cx.binary('mul', fields['beta'], emit_recip_or(cx, fields['dt'], active, 0.))
    bias = cx.select(mask, cx.binary('mul_rows', error, gain), 0.)
    rhs = cx.binary('sub', cx.binary('neg', relative), bias)
    impulse = _chol.emit_solve(cx, factor, inverse, cx.select(mask, rhs, 0.))
    impulse = cx.select(mask, impulse, 0.)
    return twist, relative, bias, response, impulse


def _advance(cx, fields, active, twist, weighted, impulse):
    terms = cx.temp(4, 12)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, terms, 4, 12, 12, 1),
                  _chol._pattern(cx, weighted, 4, 12, 12, 1), _chol._pattern(cx, impulse, 4, 12, 1, 0))
    delta = cx.temp(2, 6)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, delta, 12, 1, 1, 1),
                  _chol._pattern(cx, terms, 12, 4, 1, 12), None)
    mobility = _math._join(cx, fields['inv_mass'], fields['inv_inertia'])
    still = cx.temp(2, 1)
    cx.issue('min_cols', still, cx.binary('le', cx.binary('abs', mobility), 0.))
    dynamic = cx.binary('mul', _repeat(cx, active, 2), cx.binary('lt', still, .5))
    updated = _choose(cx, dynamic, cx.binary('add', twist, delta), twist)
    linear, spin = updated.cols(0, 3), updated.cols(3, 3)
    step = cx.select(dynamic, _repeat(cx, fields['dt'], 2), 0.)
    position = _math.emit_scale_add(cx, fields['xpos'], step, linear)
    direction, speed = emit_normalize3(cx, spin)
    rotation = _math.emit_axis_angle_to_quat(cx, direction, cx.binary('mul', step, speed))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, rotation, fields['xquat']))
    return (linear, spin, _choose(cx, dynamic, position, fields['xpos']),
            _choose(cx, dynamic, orientation, fields['xquat']))


def emit(cx, model=None, constants=None):
    fields = cx.fields
    active, axes, tangent = _frame(cx, fields)
    anchors, error, jac, weighted = _rows(cx, fields, axes, tangent)
    twist, relative, bias, response, impulse = _solve(cx, fields, active, error, jac, weighted)
    state = _advance(cx, fields, active, twist, weighted, impulse)
    outputs = anchors, axes, error, jac, relative, bias, response, impulse, *state, cx.binary('lt', active, .5)
    fields.update(zip(BINDING.writes, outputs, strict=True))


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads, _INPUTS, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    refs = tuple(cx.fields[name].ref() for name in BINDING.writes)
    sizes = tuple((128, G, *cx.fields[name].shape) for name in BINDING.writes)
    cx.instructions['DMA'] = len(_INPUTS) + len(refs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        args = xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _chol.execute_ops(slots, ops)
        outputs = []
        for index in range(len(refs)):
            dtype = nl.int32 if index == len(refs) - 1 else nl.float32
            output = nl.ndarray(sizes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=_conv._view(slots, refs[index]))
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(_INPUTS)], input_dtypes=(np.float32,) * 10 + (np.int32,))


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    data = bind(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
    result = build().simulate(data)
    return CylindricalResult(*(getattr(result, name) for name in BINDING.writes))
