"""Resident particle prediction, parallel cluster fits and simultaneous projection."""

from itertools import combinations
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ShapeMatchingStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


BINDING = Binding('pbd_shape_matching', ('timestep', 'position', 'velocity', 'acceleration', 'mass',
                                         'rest_position', 'fixed', 'valid'), ShapeMatchingStep._fields)
_EPS = float(np.finfo(np.float32).eps)
_PAIRS = tuple(combinations(range(4), 2))


def _maximum_abs(cx, tile):
    work = cx.binary('abs', tile)
    cx.issue('neg', work, work)
    result = cx.temp(tile.shape[0], 1)
    cx.issue('min_cols', result, work)
    cx.issue('neg', result, result)
    cx.release(work)
    return result


def _positive_or_one(cx, value):
    zero = cx.binary('fill', value, 0.)
    positive = cx.binary('greater', value, zero)
    result = cx.select(positive, value, 1.)
    _math._release(cx, zero, positive)
    return result


def _angle(cx, gap, cross):
    square = cx.binary('mul', gap, gap)
    term = cx.binary('mul', cross, cross)
    cx.issue('add', square, square, term)
    safe = _positive_or_one(cx, square)
    inverse = emit_rsqrt(cx, safe)
    length = cx.binary('mul', safe, inverse)
    negative = cx.binary('signbit', gap)
    minus = cx.binary('neg', length)
    cx.issue('copy_if', length, minus, negative)
    cx.issue('add', length, length, gap)
    reciprocal = emit_recip(cx, length)
    tangent = cx.binary('mul', cross, reciprocal)
    cx.issue('mul', square, tangent, tangent)
    cx.issue('offset', square, square, 1.)
    cosine = emit_rsqrt(cx, square)
    sine = cx.binary('mul', tangent, cosine)
    _math._release(cx, square, term, safe, inverse, length, negative, minus, reciprocal, tangent)
    return cosine, sine


def _mix(cx, first, second, cosine, sine):
    left = _math._scale(cx, cosine, first)
    right = _math._scale(cx, cosine, second)
    subtract = _math._scale(cx, sine, second)
    add = _math._scale(cx, sine, first)
    cx.issue('sub', left, left, subtract)
    cx.issue('add', right, right, add)
    _math._release(cx, subtract, add)
    return left, right


def _jacobi(cx, form, sweeps):
    """Four diagonal and six upper entries per cluster, basis stored by column."""
    basis = []
    for index in range(4):
        column = cx.temp(form.shape[0], 4)
        cx.issue('fill', column, column, 0.)
        cx.issue('fill', column.cols(index), column.cols(index), 1.)
        basis.append(column)
    resolution = _maximum_abs(cx, form)
    cx.issue('scale', resolution, resolution, _EPS**2)
    threshold = _math._join(cx, *([resolution] * 10))
    cx.release(resolution)

    def entry(row, col):
        return form.cols(4 + _PAIRS.index(tuple(sorted((row, col)))))

    for _ in range(sweeps):
        for left, right in _PAIRS:
            magnitude = cx.binary('abs', form)
            keep = cx.binary('greater', magnitude, threshold)
            clean = cx.select(keep, form, 0.)
            cx.issue('copy', form, clean)
            _math._release(cx, magnitude, keep, clean)
            first, second, off = form.cols(left), form.cols(right), entry(left, right)
            gap = cx.binary('sub', second, first)
            cross = cx.binary('scale', off, 2.)
            cosine, sine = _angle(cx, gap, cross)
            _math._release(cx, gap, cross)
            for axis in range(4):
                if axis not in (left, right):
                    start, end = entry(axis, left), entry(axis, right)
                    low, high = _mix(cx, start, end, cosine, sine)
                    cx.issue('copy', start, low)
                    cx.issue('copy', end, high)
                    _math._release(cx, low, high)
            low, upper = _mix(cx, first, off, cosine, sine)
            lower, high = _mix(cx, off, second, cosine, sine)
            for dst, base, extra, op in ((first, low, lower, 'sub'), (second, high, upper, 'add')):
                cx.issue('mul', dst, base, cosine)
                cx.issue('mul', extra, extra, sine)
                cx.issue(op, dst, dst, extra)
            cx.issue('fill', off, off, 0.)
            _math._release(cx, low, upper, lower, high)
            old = basis[left], basis[right]
            basis[left], basis[right] = _mix(cx, *old, cosine, sine)
            _math._release(cx, *old, cosine, sine)
    best = form.cols(0)
    quat = basis[0]
    for index in range(1, 4):
        better = cx.binary('greater', form.cols(index), best)
        cx.issue('copy_if', best, form.cols(index), better)
        for axis in range(4):
            cx.issue('copy_if', quat.cols(axis), basis[index].cols(axis), better)
        cx.release(better)
    unit = _math._normalize_quat(cx, quat)
    result = _math.emit_quat_to_mat(cx, unit)
    _math._release(cx, *basis, unit, threshold)
    return result


def _fit(cx, covariance, sweeps):
    scale = _maximum_abs(cx, covariance)
    safe = _positive_or_one(cx, scale)
    inverse = emit_recip(cx, safe)
    scaled = _math._scale(cx, inverse, covariance)
    rows = [scaled.cols(3 * axis, 3) for axis in range(3)]
    minors = [_math.emit_cross(cx, rows[axis], rows[axis - 1]) for axis in range(3)]
    packed = _math._join(cx, *minors)
    largest = _maximum_abs(cx, packed)
    epsilon = cx.binary('fill', largest, _EPS)
    rank = cx.binary('greater', largest, epsilon)
    _math._release(cx, scale, safe, inverse, *minors, packed, largest, epsilon)
    form = cx.temp(scaled.shape[0], 10)
    trace = form.cols(0)
    cx.issue('add', trace, scaled.cols(0), scaled.cols(4))
    cx.issue('add', trace, trace, scaled.cols(8))
    for axis in range(3):
        diagonal = form.cols(1 + axis)
        cx.issue('scale', diagonal, scaled.cols(4 * axis), 2.)
        cx.issue('sub', diagonal, diagonal, trace)
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('sub', form.cols(4 + axis), rows[tail].cols(head), rows[head].cols(tail))
    for index, (left, right) in enumerate(combinations(range(3), 2)):
        cx.issue('add', form.cols(7 + index), rows[left].cols(right), rows[right].cols(left))
    rotation = _jacobi(cx, form, sweeps)
    _math._release(cx, form, scaled)
    return rotation, rank


def _center(cx, points, weights, nodes):
    center = cx.temp(1, 3)
    cx.issue('fill', center, center, 0.)
    for node, weight in zip(nodes, weights, strict=True):
        product = _math._scale(cx, weight, points.rows(node, 1))
        cx.issue('add', center, center, product)
        cx.release(product)
    offsets = [cx.binary('sub', points.rows(node, 1), center) for node in nodes]
    cx.release(center)
    return offsets


def _finite_environment(cx, projected, rest):
    finite = cx.binary('fill', projected.rows(0, 1).cols(0), 1.)
    for field in (projected, rest):
        magnitude = cx.binary('abs', field)
        components = cx.binary('lt', magnitude, float('inf'))
        rows = cx.temp(field.shape[0], 1)
        cx.issue('min_cols', rows, components)
        for node in range(field.shape[0]):
            cx.issue('mul', finite, finite, rows.rows(node, 1))
        _math._release(cx, magnitude, components, rows)
    return finite


def _project(cx, projected, rest, mass, present, dynamic, clusters, sweeps):
    finite = _finite_environment(cx, projected, rest)
    covariance = cx.temp(len(clusters), 9)
    fits = []
    for index, nodes in enumerate(clusters):
        total = cx.binary('fill', mass.rows(0, 1), 0.)
        count = cx.binary('fill', total, 0.)
        for node in nodes:
            cx.issue('add', total, total, mass.rows(node, 1))
            cx.issue('add', count, count, present.rows(node, 1))
        enough = cx.binary('ge', count, 3.)
        safe = _positive_or_one(cx, total)
        inverse = emit_recip(cx, safe)
        weights = [cx.binary('mul', mass.rows(node, 1), inverse) for node in nodes]
        offsets = _center(cx, rest, weights, nodes)
        relative = _center(cx, projected, weights, nodes)
        fits.append((enough, offsets, relative))
        weighted = [_math._scale(cx, weight, offset) for weight, offset in zip(weights, offsets, strict=True)]
        for row in range(3):
            for col in range(3):
                _math._products(cx, covariance.rows(index, 1).cols(3 * row + col),
                                ((point.cols(row), arm.cols(col))
                                 for point, arm in zip(relative, weighted, strict=True)))
        _math._release(cx, total, count, safe, inverse, *weights, *weighted)
    rotation, rank = _fit(cx, covariance, sweeps)
    summed = cx.binary('fill', projected, 0.)
    counts = cx.binary('fill', mass, 0.)
    for index, (nodes, (enough, offsets, relative)) in enumerate(zip(clusters, fits, strict=True)):
        solved = cx.binary('mul', enough, rank.rows(index, 1))
        cx.issue('mul', solved, solved, finite)
        for node, offset, point in zip(nodes, offsets, relative, strict=True):
            active = cx.select(dynamic.rows(node, 1), solved, 0.)
            count = counts.rows(node, 1)
            cx.issue('add', count, count, active)
            delta = _math.emit_mat_vec(cx, rotation.rows(index, 1), offset)
            cx.issue('sub', delta, delta, point)
            for axis in range(3):
                correction = cx.select(active, delta.cols(axis), 0.)
                dst = summed.rows(node, 1).cols(axis)
                cx.issue('add', dst, dst, correction)
                cx.release(correction)
            _math._release(cx, active, delta, point, offset)
        _math._release(cx, enough, solved)
    divisor = _positive_or_one(cx, counts)
    inverse = emit_recip(cx, divisor)
    average = _math._scale(cx, inverse, summed)
    cx.issue('add', projected, projected, average)
    _math._release(cx, finite, covariance, rotation, rank, counts, summed, divisor, inverse, average)


def _recover(cx, projected, fields):
    delta = cx.binary('sub', projected, fields['original_position'])
    step = cx.binary('fill', delta, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'])
    speed = emit_div(cx, delta, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    result = cx.binary('fill', speed, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), speed.cols(axis), fields['dynamic'])
    _math._release(cx, delta, step, speed)
    return result


def emit(cx, model, constants):
    clusters, iterations, sweeps = model
    fields = cx.fields
    particles = fields['mass'].shape[0]
    one = cx.binary('fill', fields['mass'], 1.)
    zero = cx.binary('fill', one, 0.)
    mobility = cx.select(fields['fixed'], zero, one)
    present = cx.select(fields['valid'], one, 0.)
    mass = cx.select(fields['valid'], fields['mass'], 0.)
    rest = cx.binary('fill', fields['rest_position'], 0.)
    for axis in range(3):
        cx.issue('copy_if', rest.cols(axis), fields['rest_position'].cols(axis), fields['valid'])
    cx.fields = dict(fields, inv_mass=mobility, gravity=cx.binary('fill', fields['timestep'], 0.),
                     force=fields['acceleration'], original_position=cx.temp(particles, 3),
                     predicted_velocity=cx.temp(particles, 3), dynamic=cx.temp(particles, 1, nl.int32),
                     fixed=cx.temp(particles, 1, nl.int32), predicted_position=cx.temp(particles, 3))
    pbd_predict.emit(cx, particles, ())
    predicted = cx.fields['predicted_position']
    projected = cx.binary('copy', predicted)
    if clusters:
        for _ in range(iterations):
            _project(cx, projected, rest, mass, present, cx.fields['dynamic'], clusters, sweeps)
    fields.update(predicted_position=predicted, position=projected, velocity=_recover(cx, projected, cx.fields))
    cx.fields = fields


def build(membership, iterations=1, rotation_sweeps=5, G=1):
    if membership.ndim != 2 or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    for count, minimum in ((iterations, 0), (rotation_sweeps, 1)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < minimum:
            raise ValueError('expected nonnegative iterations and positive rotation_sweeps')
    clusters = [np.flatnonzero(row).tolist() for row in membership if row.sum() >= 3]
    cx = conv.Context(G)
    for name in BINDING.reads:
        rows = 1 if name == 'timestep' else membership.shape[1]
        mask = name in ('fixed', 'valid')
        cx.fields[name] = cx.temp(rows, 1 if mask or name == 'mass' else 3, nl.int32 if mask else nl.float32)
    emit(cx, (clusters, iterations, rotation_sweeps), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def shape_kernel(timestep, position, velocity, acceleration, mass, rest_position, fixed, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, rest_position, fixed, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       shape_kernel, shapes[:inputs], (np.float32,) * 6 + (np.int32,) * 2)


def pbd_shape_matching(timestep, position, velocity, acceleration, mass, rest_position, membership,
                       fixed, valid, iterations, rotation_sweeps=5) -> ShapeMatchingStep:
    if position.ndim != 3 or position.shape[-1] != 3 or any(
            field.shape != position.shape for field in (velocity, acceleration, rest_position)):
        raise ValueError('expected matching (E,P,3) vectors')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, rest_position, mass)):
        raise TypeError('expected float32 particle fields')
    if (mass.shape != position.shape[:2] or membership.shape[1:] != (position.shape[1],)
            or any(mask.shape != mass.shape or mask.dtype != np.bool_ for mask in (fixed, valid))):
        raise ValueError('inconsistent particle shapes or masks')
    if not (np.isfinite(mass[valid]) & (mass[valid] > 0)).all():
        raise ValueError('valid particles require positive finite mass')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive timestep')
    kernel = build(membership, iterations, rotation_sweeps)
    nenv = len(position)
    if not nenv or not position.shape[1]:
        return ShapeMatchingStep(*(position.copy() for _ in BINDING.writes))
    data = SimpleNamespace(nenv=nenv, timestep=np.full((nenv, 3), step, np.float32), position=position,
                           velocity=velocity, acceleration=acceleration, mass=mass, rest_position=rest_position,
                           fixed=fixed, valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return ShapeMatchingStep(*(np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)))
