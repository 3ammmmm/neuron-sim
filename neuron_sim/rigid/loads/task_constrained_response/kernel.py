"""Directional response by Cholesky whitening and one-sided Jacobi rotations."""

from itertools import combinations
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class TaskResponse(NamedTuple):
    free: np.ndarray
    efc_force: np.ndarray
    qfrc_constraint: np.ndarray
    constrained: np.ndarray
    mobility: np.ndarray
    effective_mass: np.ndarray
    reachable: np.ndarray
    valid: np.ndarray


BINDING = Binding('task_constrained_response', ('mass', 'direction', 'efc_J', 'efc_R', 'active'),
                  TaskResponse._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _scale(cx, vector, scalar):
    width = vector.shape[1]
    result = cx.temp(1, width)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, result, 1, width, 0, 1),
                  _chol._pattern(cx, vector, 1, width, 0, 1), _chol._pattern(cx, scalar, 1, width, 0, 0))
    return result


def _masked(cx, vector, flag):
    ones = cx.binary('fill', vector, 1.)
    mask = _scale(cx, ones, flag)
    result = cx.select(mask, vector, 0.)
    _release(cx, ones, mask)
    return result


def _check(cx, vector):
    valid = cx.fields['valid']
    exponent = cx.binary('mask_bits', vector, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    good = cx.temp(1, 1)
    cx.issue('min_cols', good, exponent)
    cx.issue('mul', valid, valid, good)
    _release(cx, exponent, good)


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    result = cx.temp(1, 1)
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _sqrt(cx, value):
    nonpositive = cx.binary('le', value, 0.)
    one = cx.binary('fill', value, 1.)
    safe = cx.select(nonpositive, one, value)
    inverse = emit_rsqrt(cx, safe)
    result = cx.binary('mul', value, inverse)
    _release(cx, nonpositive, one, safe, inverse)
    return result


def _rotate(cx, first, second, width):
    """Orthogonalize the augmented rows, rotating the trailing identity with them."""
    left, right = first.cols(0, width), second.cols(0, width)
    norm1, norm2, cross = _dot(cx, left, left), _dot(cx, right, right), _dot(cx, left, right)
    diff = cx.binary('sub', norm1, norm2)
    cx.issue('scale', cross, cross, 2.)
    square = cx.binary('mul', diff, diff)
    other = cx.binary('mul', cross, cross)
    cx.issue('add', square, square, other)
    radius = _sqrt(cx, square)
    base = cx.binary('abs', diff)
    cx.issue('add', base, base, radius)
    flip = cx.binary('lt', diff, 0.)
    opposite = cx.binary('neg', cross)
    cx.issue('copy_if', cross, opposite, flip)
    _release(cx, norm1, norm2, diff, square, radius, flip, opposite)
    length = cx.binary('mul', base, base)
    cx.issue('add', length, length, other)
    zero = cx.binary('le', length, 0.)
    one = cx.binary('fill', length, 1.)
    cx.issue('copy_if', length, one, zero)
    inverse = emit_rsqrt(cx, length)
    cosine = cx.binary('mul', base, inverse)
    sine = cx.binary('mul', cross, inverse)
    cx.issue('copy_if', cosine, one, zero)
    _release(cx, base, inverse, cross, length, other, zero, one)
    scaled1, scaled2 = _scale(cx, first, cosine), _scale(cx, second, cosine)
    delta1, delta2 = _scale(cx, second, sine), _scale(cx, first, sine)
    cx.issue('add', first, scaled1, delta1)
    cx.issue('sub', second, scaled2, delta2)
    _release(cx, scaled1, scaled2, delta1, delta2, sine, cosine)


def _substitute(cx, lower, inverse, values, backward=False):
    size = lower.shape[0]
    for col in reversed(range(size)) if backward else range(size):
        current = values.cols(col)
        cx.issue('mul_rows', current, current, inverse.rows(col, 1))
        for target in range(col) if backward else range(col + 1, size):
            entry = lower.rows(max(col, target), 1).cols(min(col, target))
            term = cx.binary('mul_rows', current, entry)
            cx.issue('sub', values.cols(target), values.cols(target), term)
            cx.release(term)


def _normalize(cx, rows, width):
    """Scale the entire augmented matrix equally before squaring Gram entries."""
    matrix = rows.cols(0, width)
    magnitude = cx.binary('abs', matrix)
    cx.issue('neg', magnitude, magnitude)
    minimum = cx.temp(rows.shape[0], 1)
    cx.issue('min_cols', minimum, magnitude)
    cx.release(magnitude)
    cx.issue('neg', minimum, minimum)
    maximum = cx.binary('copy', minimum.rows(0, 1))
    for index in range(1, rows.shape[0]):
        candidate = minimum.rows(index, 1)
        larger = cx.binary('greater', candidate, maximum)
        cx.issue('copy_if', maximum, candidate, larger)
        cx.release(larger)
    cx.release(minimum)
    zero = cx.binary('fill', maximum, 0.)
    nonzero = cx.binary('greater', maximum, zero)
    scale = emit_recip_or(cx, maximum, nonzero, 1.)
    _release(cx, zero, nonzero, maximum)
    for index in range(rows.shape[0]):
        row = matrix.rows(index, 1)
        scaled = _scale(cx, row, scale)
        cx.issue('copy', row, scaled)
        cx.release(scaled)
    return scale


def _project(cx, rows, residual, mobility, nv, nrow):
    width = nv + nrow
    scale = _normalize(cx, rows, width)
    sweeps = 1 if nrow <= 2 else 4 + nrow.bit_length()
    for _ in range(sweeps):
        for first, second in combinations(range(nrow), 2):
            _rotate(cx, rows.rows(first, 1), rows.rows(second, 1), width)
    norms = cx.temp(1, nrow)
    largest = cx.binary('fill', mobility, 0.)
    for index in range(nrow):
        row = rows.rows(index, 1).cols(0, width)
        norm = _dot(cx, row, row)
        cx.issue('copy', norms.cols(index), norm)
        larger = cx.binary('greater', norm, largest)
        cx.issue('copy_if', largest, norm, larger)
        _release(cx, norm, larger)
    _check(cx, norms)
    cutoff = (width * 2.**-23)**2
    zero = cx.binary('fill', largest, 0.)
    restricted = cx.binary('greater', largest, zero)
    cx.release(zero)
    cx.issue('scale', largest, largest, cutoff)
    threshold = cx.binary('scale', mobility, cutoff)
    retained = cx.temp(1, nrow)
    for index in range(nrow):
        cx.issue('greater', retained.cols(index), norms.cols(index), largest)
    reciprocal = emit_recip_or(cx, norms, retained, 0.)
    _release(cx, norms, retained)
    force = cx.fields['efc_force']
    cx.issue('fill', force, force, 0.)
    for index in range(nrow):
        row = rows.rows(index, 1)
        basis = row.cols(0, width)
        weight = _dot(cx, residual, basis)
        cx.issue('mul', weight, weight, reciprocal.cols(index))
        projection = _scale(cx, basis, weight)
        contribution = _scale(cx, row.cols(width, nrow), weight)
        cx.issue('sub', residual, residual, projection)
        cx.issue('sub', force, force, contribution)
        _release(cx, weight, projection, contribution)
    restored = _scale(cx, force, scale)
    cx.issue('mul', force, restored, cx.fields['active'])
    _release(cx, restored, scale)
    energy = _dot(cx, residual, residual)
    _check(cx, energy)
    mobile = cx.binary('greater', energy, threshold)
    cx.issue('mul', energy, energy, mobile)
    cx.issue('copy_if', mobility, energy, restricted)
    _release(cx, largest, reciprocal, energy, threshold, mobile, restricted)


def emit(cx, model, constants):
    fields = cx.fields
    mass, task, valid = fields['mass'], fields['direction'], fields['valid']
    free, reaction, result = fields['free'], fields['qfrc_constraint'], fields['constrained']
    mobility, reachable = fields['mobility'], fields['reachable']
    nv = mass.shape[0]
    nrow = fields['efc_J'].shape[0] if 'efc_J' in fields else 0
    cx.issue('fill', valid, valid, 1.)
    _check(cx, task)
    for index in range(nv):
        row = mass.rows(index, 1)
        _check(cx, row)
        for col in range(index):
            diff = cx.binary('sub', row.cols(col), mass.rows(col, 1).cols(index))
            magnitude = cx.binary('abs', diff)
            cx.issue('le', magnitude, magnitude, 0.)
            cx.issue('mul', valid, valid, magnitude)
            _release(cx, diff, magnitude)
    lower = cx.temp(nv, nv)
    for index in range(nv):
        clean = _masked(cx, mass.rows(index, 1), valid)
        cx.issue('copy', lower.rows(index, 1), clean)
        cx.release(clean)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('le', failed, failed, 0.)
    cx.issue('mul', valid, valid, failed)
    cx.release(failed)
    values = cx.temp(nrow + 1, nv)
    load = values.rows(0, 1)
    clean_task = _masked(cx, task, valid)
    cx.issue('copy', load, clean_task)
    cx.release(clean_task)
    cx.issue('fill', reaction, reaction, 0.)
    if nrow:
        active = fields['active']
        reg = cx.select(active, fields['efc_R'], 0.)
        _check(cx, reg)
        nonnegative = cx.binary('ge', reg, 0.)
        good = cx.temp(1, 1)
        cx.issue('min_cols', good, nonnegative)
        cx.issue('mul', valid, valid, good)
        _release(cx, good, nonnegative)
        jac = cx.temp(nrow, nv)
        for index in range(nrow):
            clean = _masked(cx, fields['efc_J'].rows(index, 1), active.cols(index))
            _check(cx, clean)
            cx.issue('copy', jac.rows(index, 1), clean)
            cx.release(clean)
        for index in range(nrow):
            clean = _masked(cx, jac.rows(index, 1), valid)
            cx.issue('copy', values.rows(index + 1, 1), clean)
            cx.release(clean)
    _substitute(cx, lower, inverse, values)
    cx.issue('copy', free, load)
    _substitute(cx, lower, inverse, free, True)
    total = _dot(cx, task, free)
    cx.issue('copy', mobility, total)
    cx.release(total)
    _check(cx, mobility)
    if nrow:
        safe = _masked(cx, reg, valid)
        soft = _sqrt(cx, safe)
        rows = cx.temp(nrow, nv + 2 * nrow)
        cx.issue('fill', rows, rows, 0.)
        cx.issue('copy', rows.cols(0, nv), values.rows(1, nrow))
        for index in range(nrow):
            row = rows.rows(index, 1)
            cx.issue('copy', row.cols(nv + index), soft.cols(index))
            unit = row.cols(nv + nrow + index)
            cx.issue('fill', unit, unit, 1.)
        _release(cx, soft, safe, reg)
        residual = cx.temp(1, nv + nrow)
        cx.issue('fill', residual, residual, 0.)
        cx.issue('copy', residual.cols(0, nv), load)
        _project(cx, rows, residual, mobility, nv, nrow)
        cx.issue('copy', result, residual.cols(0, nv))
        _release(cx, rows, residual)
        _substitute(cx, lower, inverse, result, True)
        for index in range(nrow):
            term = _scale(cx, jac.rows(index, 1), fields['efc_force'].cols(index))
            cx.issue('add', reaction, reaction, term)
            cx.release(term)
        cx.release(jac)
    else:
        cx.issue('copy', result, free)
    _release(cx, lower, inverse, values)
    zero = cx.binary('fill', mobility, 0.)
    cx.issue('greater', reachable, mobility, zero)
    effective = emit_recip_or(cx, mobility, reachable, 0.)
    cx.issue('copy', fields['effective_mass'], effective)
    _release(cx, zero, effective)
    if nrow:
        locked = cx.binary('le', reachable, 0.)
        negative = cx.binary('neg', task)
        ones = cx.binary('fill', task, 1.)
        mask = _scale(cx, ones, locked)
        cx.issue('copy_if', reaction, negative, mask)
        cx.issue('fill', ones, ones, 0.)
        cx.issue('copy_if', result, ones, mask)
        _release(cx, locked, negative, ones, mask)
    outputs = [fields[name] for name in BINDING.writes[:-2] if name in fields]
    for output in outputs:
        _check(cx, output)
    for output in outputs:
        clean = _masked(cx, output, valid)
        cx.issue('copy', output, clean)
        cx.release(clean)
    cx.issue('mul', reachable, reachable, valid)


def build(m=None, G=1, *, nv=None, nrow=None):
    if m is not None:
        count = make_constraint_layout(m).nefc_max if nrow is None else nrow
        return m.cache((__name__, G, count), lambda: build(G=G, nv=m.nv, nrow=count))
    if not isinstance(nv, int) or nv < 1 or not isinstance(nrow, int) or nrow < 0:
        raise ValueError('expected positive nv and nonnegative nrow')
    cx = _conv.Context(G)
    shapes = ((nv, nv), (1, nv), (nrow, nv), (1, nrow), (1, nrow), (1, nv), (1, nrow),
              (1, nv), (1, nv), *((1, 1),) * 4)
    for name, shape in zip(BINDING.reads + BINDING.writes, shapes, strict=True):
        if all(shape):
            cx.fields[name] = cx.temp(*shape)
    reads = tuple(name for name in BINDING.reads if name in cx.fields)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, m, ())
    slots_shape, ops = tuple(cx.shapes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] = len(reads) + len(writes)

    def execute(args):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in slots_shape]
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            dtype = nl.int32 if index >= indices[-2] else nl.float32
            out = nl.ndarray(slots_shape[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    @nki.jit
    def constrained(mass, direction, efc_J, efc_R, active):
        return execute((mass, direction, efc_J, efc_R, active))

    @nki.jit
    def unconstrained(mass, direction):
        return execute((mass, direction))

    dtypes = tuple(np.int32 if name == 'active' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        constrained if nrow else unconstrained, slots_shape[:len(reads)], dtypes, reads, writes)


def bind(mass, direction, efc_J, efc_R, active):
    matrix = np.asarray(mass)
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2] or matrix.dtype != np.float32:
        raise ValueError('expected a float32 square mass batch')
    nenv, nv = matrix.shape[:2]
    task, jac, reg = (np.asarray(value, np.float32) for value in (direction, efc_J, efc_R))
    mask = np.asarray(active)
    if task.shape != (nenv, nv) or jac.ndim != 3 or jac.shape[::2] != (nenv, nv):
        raise ValueError('incompatible direction or efc_J')
    if reg.shape != jac.shape[:2] or mask.shape != reg.shape or mask.dtype != bool:
        raise ValueError('expected efc_R and boolean active per row')
    outputs = [np.empty_like(value) for value in (task, reg, task, task)]
    outputs.extend(np.empty(nenv, dtype) for dtype in (np.float32, np.float32, bool, bool))
    return _Data(nenv, np.float32, matrix, task, jac, reg, mask, *outputs)


def run(mass, direction, efc_J, efc_R, active):
    data = bind(mass, direction, efc_J, efc_R, active)
    result = build(nv=data.mass.shape[1], nrow=data.active.shape[1]).simulate(data)
    return TaskResponse(*(getattr(result, name) for name in BINDING.writes))
