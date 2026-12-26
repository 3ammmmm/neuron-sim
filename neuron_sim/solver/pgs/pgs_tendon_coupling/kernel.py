"""Resident polynomial tendon equalities and fixed-budget velocity PGS."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pgs_tendon_coupling', ('ten_length', 'ten_J', 'qvel', 'inv_mass', 'eq_active', 'efc_R', 'gain'),
                  ('active', 'efc_pos', 'efc_J', 'impulse', 'qvel', 'efc_vel', 'residual'))


def _expand(cx, scalar, width):
    result = cx.temp(1, width)
    for col in range(width):
        cx.issue('copy', result.cols(col), scalar)
    return result


def _dot(cx, dest, matrix, vector):
    products = cx.binary('mul_rows', matrix, vector)
    cx.issue('sum_cols', dest, products)
    cx.release(products)


def _horner(cx, delta, coefficients):
    value = cx.binary('scale', delta, coefficients[-1])
    for coefficient in reversed(coefficients[1:-1]):
        cx.issue('offset', value, value, coefficient)
        cx.issue('mul', value, value, delta)
    cx.issue('offset', value, value, coefficients[0])
    return value


def _geometry(cx, length, arms, base, first, second, coeff):
    gap = cx.binary('offset', length.cols(first), -base[first])
    cx.issue('offset', gap, gap, -coeff[0])
    primary = arms.rows(first, 1)
    if second < 0:
        return gap, cx.binary('copy', primary)
    delta = cx.binary('offset', length.cols(second), -base[second])
    poly = _horner(cx, delta, coeff[1:])
    cx.issue('mul', poly, poly, delta)
    cx.issue('sub', gap, gap, poly)
    cx.release(poly)
    slope = _horner(cx, delta, (coeff[1], 2 * coeff[2], 3 * coeff[3], 4 * coeff[4]))
    cx.release(delta)
    jac = _expand(cx, slope, primary.shape[1])
    cx.release(slope)
    cx.issue('mul', jac, jac, arms.rows(second, 1))
    cx.issue('sub', jac, primary, jac)
    return gap, jac


def emit(cx, ten_length, ten_J, qvel, inv_mass, eq_active, efc_R, gain, base, pairs, iterations):
    """Borrow frame tiles, returning seven owned tiles in the reference's output order."""
    rows, width = len(pairs), qvel.shape[1]
    active = cx.temp(1, rows, nl.int32)
    cx.issue('fill', active, active, 0)
    pos = cx.temp(1, rows)
    jac = cx.temp(rows, width)
    response = cx.temp(rows, width)
    diagonal = cx.temp(1, rows)
    for row, (first, second, coeff) in enumerate(pairs):
        gap, joint = _geometry(cx, ten_length, ten_J, base, first, second, coeff)
        column = cx.temp(width, 1)
        _dot(cx, column, inv_mass, joint)
        direction = cx.temp(1, width)
        for col in range(width):
            cx.issue('copy', direction.cols(col), column.rows(col, 1))
        cx.release(column)
        entry = diagonal.cols(row)
        _dot(cx, entry, joint, direction)
        zero = cx.binary('fill', entry, 0.)
        positive = cx.binary('greater', entry, zero)
        cx.issue('copy_if', active.cols(row), eq_active.cols(row), positive)
        cx.release(positive)
        cx.issue('copy', pos.cols(row), zero)
        cx.release(zero)
        cx.issue('copy_if', pos.cols(row), gap, active.cols(row))
        cx.release(gap)
        mask = _expand(cx, active.cols(row), width)
        for dest, source in ((jac.rows(row, 1), joint), (response.rows(row, 1), direction)):
            cx.issue('fill', dest, dest, 0.)
            cx.issue('copy_if', dest, source, mask)
            cx.release(source)
        cx.release(mask)

    regularizer = cx.select(active, efc_R, 0.)
    bias = cx.binary('mul', gain, pos)
    impulse = cx.binary('fill', pos, 0.)
    velocity = cx.binary('copy', qvel)
    if iterations:
        cx.issue('add', diagonal, diagonal, regularizer)
        safe = cx.select(active, diagonal, 1.)
        inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
        cx.release(safe)
        for _ in range(iterations):
            for row in range(rows):
                current = impulse.cols(row)
                error = cx.temp(1, 1)
                _dot(cx, error, jac.rows(row, 1), velocity)
                cx.issue('add', error, error, bias.cols(row))
                soft = cx.binary('mul', regularizer.cols(row), current)
                cx.issue('add', error, error, soft)
                cx.release(soft)
                cx.issue('mul', error, error, inverse.cols(row))
                cx.issue('sub', current, current, error)
                update = _expand(cx, error, width)
                cx.release(error)
                cx.issue('mul', update, update, response.rows(row, 1))
                cx.issue('sub', velocity, velocity, update)
                cx.release(update)
        cx.release(inverse)
    cx.release(diagonal)
    cx.release(response)
    speed = cx.temp(1, rows)
    for row in range(rows):
        _dot(cx, speed.cols(row), jac.rows(row, 1), velocity)
    residual = cx.binary('add', speed, bias)
    cx.release(bias)
    cx.issue('mul', regularizer, regularizer, impulse)
    cx.issue('add', residual, residual, regularizer)
    cx.release(regularizer)
    return active, pos, jac, impulse, velocity, speed, residual


def build(m=None, G=1, *, nv=None, tendon_length0=None, eq_obj1id=None, eq_obj2id=None, eq_data=None, iterations=None):
    """Specialize the standalone equality block from model fields or explicit static arrays."""
    if m is not None:
        nv = m.nv if nv is None else nv
        tendon_length0 = m.tendon_length0 if tendon_length0 is None else tendon_length0
        eq_obj1id = m.eq_obj1id if eq_obj1id is None else eq_obj1id
        eq_obj2id = m.eq_obj2id if eq_obj2id is None else eq_obj2id
        eq_data = m.eq_data if eq_data is None else eq_data
        iterations = m.opt.iterations if iterations is None else iterations
    if type(iterations) is not int or iterations < 0 or not nv or nv < 0:
        raise ValueError('expected positive nv and nonnegative integer iterations')
    base = tuple(map(float, np.asarray(tendon_length0, np.float32)))
    pairs = tuple((int(first), int(second), tuple(map(float, coeff[:5])))
                  for first, second, coeff in zip(eq_obj1id, eq_obj2id, np.asarray(eq_data, np.float32), strict=True))
    if not pairs or any(not 0 <= first < len(base) or not -1 <= second < len(base) or len(coeff) != 5
                        for first, second, coeff in pairs):
        raise ValueError('expected tendon rows with valid IDs and five coefficients')
    if m is not None:
        return m.cache((__name__, G, nv, base, pairs, iterations), lambda: _build(G, nv, base, pairs, iterations))
    return _build(G, nv, base, pairs, iterations)


def _build(group, nv, base, pairs, iterations):
    cx = _conv.Context(group)
    rows = len(pairs)
    inputs = (cx.temp(1, len(base)), cx.temp(len(base), nv), cx.temp(1, nv), cx.temp(nv, nv),
              cx.temp(1, rows, nl.int32), cx.temp(1, rows), cx.temp(1, rows))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, base, pairs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(ten_length, ten_J, qvel, inv_mass, eq_active, efc_R, gain):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((ten_length, ten_J, qvel, inv_mass, eq_active, efc_R, gain)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 4 + (np.int32, np.float32, np.float32))
