"""Device-resident fitting and coupled XPBD projection of two particle clusters."""

from itertools import combinations
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding


class ClusterJoint(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    anchor: np.ndarray
    direction: np.ndarray
    constraint: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_cluster_joint', ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'rest_position',
                                       'membership', 'fixed', 'valid', 'local_anchor', 'reference_direction',
                                       'compliance'), ClusterJoint._fields)
EPS = 2.**-23


def _sum(cx, terms):
    iterator = iter(terms)
    total = next(iterator)
    for term in iterator:
        total = cx.binary('add', total, term)
    return total


def _maximum(cx, terms):
    iterator = iter(terms)
    best = next(iterator)
    for term in iterator:
        best = cx.select(cx.binary('greater', term, best), term, best)
    return best


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _discard(cx, borrowed):
    for slot in _live(cx) - borrowed:
        cx.release(conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def _jacobi(cx, matrix, sweeps):
    """Cyclic symmetric diagonalization. Each column of the basis occupies one tile."""
    op = cx.binary
    size = len(matrix)
    indices = range(size)
    rows = matrix[0][0].shape[0]
    basis = [cx.temp(rows, size) for _ in indices]
    for index, column in enumerate(basis):
        cx.issue('fill', column, column, 0.)
        cx.issue('fill', column.cols(index), column.cols(index), 1.)
    bound = _maximum(cx, (op('abs', matrix[row][col]) for row in indices for col in range(row, size)))
    threshold = op('scale', bound, EPS**2)
    start = len(cx.ops)
    for left, right in combinations(indices, 2):
        _pivot(cx, matrix, basis, threshold, left, right)
    cx.ops[start:] = [('sweeps', sweeps, tuple(cx.ops[start:]))]
    return [matrix[index][index] for index in indices], basis


def _pivot(cx, matrix, basis, threshold, left, right):
    op = cx.binary
    indices = range(len(matrix))
    borrowed = _live(cx)
    first, second = matrix[left][left], matrix[right][right]
    pivot = matrix[left][right]
    gap = op('sub', second, first)
    cross = op('scale', pivot, 2.)
    square = op('add', op('mul', gap), op('mul', cross))
    enabled = op('greater', op('abs', pivot), threshold)
    safe = cx.select(enabled, square, 1.)
    root = op('mul', safe, emit_rsqrt(cx, safe))
    denom = op('add', op('abs', gap), root)
    signed = cx.select(op('signbit', gap), op('neg', cross), cross)
    tangent = op('mul', signed, emit_recip_or(cx, denom, enabled, 0.))
    cosine = emit_rsqrt(cx, op('offset', op('mul', tangent), 1.))
    sine = op('mul', tangent, cosine)
    shift = op('mul', tangent, pivot)
    cx.issue('sub', first, first, shift)
    cx.issue('add', second, second, shift)
    cx.issue('fill', pivot, pivot, 0.)
    for axis in indices:
        if axis not in (left, right):
            before, after = matrix[axis][left], matrix[axis][right]
            temp = op('sub', op('mul', cosine, before), op('mul', sine, after))
            cx.issue('add', after, op('mul', sine, before), op('mul', cosine, after))
            cx.issue('copy', before, temp)
    before, after = basis[left], basis[right]
    for axis in indices:
        src, dst = before.cols(axis), after.cols(axis)
        temp = op('sub', op('mul', cosine, src), op('mul', sine, dst))
        cx.issue('add', dst, op('mul', sine, src), op('mul', cosine, dst))
        cx.issue('copy', src, temp)
    _discard(cx, borrowed)


def _rotation(cx, covariance, count):
    """The three gaps below the top quaternion eigenvalue are twice the inertia eigenvalues."""
    op = cx.binary
    scale = _maximum(cx, (op('abs', covariance.cols(col)) for col in range(9)))
    normalized = math._scale(cx, emit_recip_or(cx, scale, op('greater', scale, op('fill', scale, 0.)), 0.), covariance)
    trace = _sum(cx, (normalized.cols(index) for index in (0, 4, 8)))
    form = [[None] * 4 for _ in range(4)]
    form[0][0] = trace
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        forward, reverse = normalized.cols(3 * tail + head), normalized.cols(3 * head + tail)
        form[0][axis + 1] = form[axis + 1][0] = op('sub', forward, reverse)
        form[head + 1][tail + 1] = form[tail + 1][head + 1] = op('add', forward, reverse)
        form[axis + 1][axis + 1] = op('sub', op('scale', normalized.cols(axis * 4), 2.), trace)
    values, basis = _jacobi(cx, form, 5)
    best, quat = values[0], basis[0]
    runner = op('fill', best, -16.)
    for value, vector in zip(values[1:], basis[1:], strict=True):
        win = op('greater', value, best)
        runner = _maximum(cx, (runner, cx.select(win, best, value)))
        best = cx.select(win, value, best)
        for col in range(4):
            cx.issue('copy_if', quat.cols(col), vector.cols(col), win)
    spread = op('add', best, _maximum(cx, (op('neg', value) for value in values)))
    fitted = op('mul', op('ge', count, 3.), op('greater', op('sub', best, runner), op('scale', spread, 3 * EPS)))
    return math.emit_quat_to_mat(cx, math._normalize_quat(cx, quat)), fitted


def _skew(cx, vector):
    first, second, third = (vector.cols(axis) for axis in range(3))
    zero = cx.binary('fill', first, 0.)
    return math._join(cx, zero, cx.binary('neg', third), second, third, zero, cx.binary('neg', first),
                      cx.binary('neg', second), first, zero)


def _inverse_inertia(cx, covariance, rotation, fitted):
    op = cx.binary
    stretch = math.emit_mat_mat(cx, covariance, math.emit_mat_t(cx, rotation))
    symmetric = op('scale', op('add', stretch, math.emit_mat_t(cx, stretch)), -.5)
    trace = _sum(cx, (stretch.cols(index) for index in (0, 4, 8)))
    for index in (0, 4, 8):
        cx.issue('add', symmetric.cols(index), symmetric.cols(index), trace)
    rows = [symmetric.cols(3 * axis, 3) for axis in range(3)]
    cofactors = [math.emit_cross(cx, rows[(axis + 1) % 3], rows[(axis + 2) % 3]) for axis in range(3)]
    determinant = math.emit_dot3(cx, rows[0], cofactors[0])
    return math._scale(cx, emit_recip_or(cx, determinant, fitted, 0.), math._join(cx, *cofactors))


def _repeat(cx, source, count):
    return conv.gather_static(cx, source, [0] * count)


def _reduce_nodes(cx, tile):
    return _sum(cx, (tile.rows(node, 1) for node in range(tile.shape[0])))


def _center(cx, points, weights):
    return _reduce_nodes(cx, math._scale(cx, weights, points))


def _linearize(cx, points, weights, offsets, count, unit):
    op = cx.binary
    particles = points.shape[0]
    centers, covariances = [], []
    for weight, offset in zip(weights, offsets, strict=True):
        center = _center(cx, points, weight)
        centers.append(center)
        relative = op('sub', points, _repeat(cx, center, particles))
        weighted = math._scale(cx, weight, offset)
        covariances.append(math._join(cx, *(_reduce_nodes(cx, math._scale(cx, relative.cols(axis), weighted))
                                            for axis in range(3))))
    covariance, center = cx.temp(2, 9), cx.temp(2, 3)
    for side in range(2):
        cx.issue('copy', covariance.rows(side, 1), covariances[side])
        cx.issue('copy', center.rows(side, 1), centers[side])
    rotation, fitted = _rotation(cx, covariance, count)
    inverse = _inverse_inertia(cx, covariance, rotation, fitted)
    lever = math.emit_mat_vec(cx, rotation, cx.fields['local_anchor'])
    direction = math.emit_mat_vec(cx, rotation, unit)
    anchor = op('add', center, lever)
    transforms = [math.emit_mat_mat(cx, op('neg', _skew(cx, vector)), inverse) for vector in (lever, direction)]
    blocks = []
    for side in range(2):
        arms = math.emit_mat_vec(cx, _repeat(cx, rotation.rows(side, 1), particles), offsets[side])
        skew = _skew(cx, arms)
        translation, alignment = [math.emit_mat_mat(cx, _repeat(cx, matrix.rows(side, 1), particles), skew)
                                  for matrix in transforms]
        for index in (0, 4, 8):
            cx.issue('offset', translation.cols(index), translation.cols(index), 1.)
        blocks.append(math._scale(cx, weights[side], math._join(cx, translation, alignment)))
    gradient = op('sub', *blocks)
    both = op('mul', fitted.rows(0, 1), fitted.rows(1, 1))
    constraint = math._join(cx, *(op('sub', vector.rows(0, 1), vector.rows(1, 1)) for vector in (anchor, direction)))
    return (math._scale(cx, fitted, anchor), math._scale(cx, fitted, direction), math._scale(cx, both, constraint),
            gradient, both)


def _solve(cx, matrix, rhs, regular):
    """Select symmetric elimination or a rank-truncated spectral inverse per environment."""
    op = cx.binary
    indices = range(6)
    upper = [row.copy() for row in matrix]
    reduced = rhs.copy()
    for pivot in indices:
        inverse = emit_recip_or(cx, upper[pivot][pivot], regular, 0.)
        for row in range(pivot + 1, 6):
            factor = op('mul', upper[pivot][row], inverse)
            for col in range(row, 6):
                upper[row][col] = op('sub', upper[row][col], op('mul', factor, upper[pivot][col]))
            reduced[row] = op('sub', reduced[row], op('mul', factor, reduced[pivot]))
        upper[pivot][pivot] = inverse
    for row in reversed(indices):
        for col in range(row + 1, 6):
            reduced[row] = op('sub', reduced[row], op('mul', upper[row][col], reduced[col]))
        reduced[row] = op('mul', reduced[row], upper[row][row])
    values, basis = _jacobi(cx, matrix, 6)
    cutoff = op('scale', _maximum(cx, (op('abs', value) for value in values)), 6 * EPS)
    terms = []
    for value, column in zip(values, basis, strict=True):
        inverse = emit_recip_or(cx, value, op('greater', op('abs', value), cutoff), 0.)
        dot = _sum(cx, (op('mul', column.cols(row), rhs[row]) for row in indices))
        terms.append(math._scale(cx, op('mul', inverse, dot), column))
    pseudo = _sum(cx, terms)
    return [cx.select(regular, reduced[row], pseudo.cols(row)) for row in indices]


def _gram_entry(cx, weighted, gradient):
    return _reduce_nodes(cx, math.emit_dot3(cx, weighted, gradient))


def _response(cx, gradient, inv_mass, fitted, final):
    op = cx.binary
    weighted = math._scale(cx, inv_mass, gradient)
    matrix = [[None] * 6 for _ in range(6)]
    for row in range(6):
        for col in range(row + 1):
            if row == col or not final:
                matrix[row][col] = matrix[col][row] = _gram_entry(
                    cx, weighted.cols(3 * row, 3), gradient.cols(3 * col, 3))
    trace = _sum(cx, (matrix[row][row] for row in range(6)))
    active = op('mul', fitted, op('greater', trace, op('fill', trace, 0.)))
    return matrix, weighted, active


def emit(cx, model, constants=()):
    particles, iterations = model
    fields, op = cx.fields, cx.binary
    valid, fixed = fields['valid'], fields['fixed']
    mass = cx.select(valid, fields['mass'], 0.)
    zero = op('fill', mass, 0.)
    mobile = cx.select(fixed, zero, op('greater', mass, zero))
    inv_mass = emit_recip_or(cx, mass, mobile, 0.)
    dt = fields['timestep']
    step = _repeat(cx, dt, particles)
    velocity = op('add', fields['velocity'], math._scale(cx, step, fields['acceleration']))
    prediction = op('add', fields['position'], math._scale(cx, step, velocity))
    rest = cx.temp(particles, 3)
    for axis in range(3):
        original = cx.select(valid, fields['position'].cols(axis), 0.)
        cx.issue('copy', prediction.cols(axis), cx.select(mobile, prediction.cols(axis), original))
        cx.issue('copy', rest.cols(axis), cx.select(valid, fields['rest_position'].cols(axis), 0.))
    weights, offsets = [], []
    count = cx.temp(2, 1)
    for side in range(2):
        masses = cx.temp(particles, 1)
        for node in range(particles):
            mask = fields['membership'].rows(side, 1).cols(node)
            cx.issue('copy', masses.rows(node, 1), cx.select(mask, mass.rows(node, 1), 0.))
        cx.issue('copy', count.rows(side, 1), _reduce_nodes(cx, op('greater', masses, zero)))
        total = _reduce_nodes(cx, masses)
        inverse = emit_recip_or(cx, total, op('greater', total, zero.rows(0, 1)), 0.)
        weight = op('mul_rows', masses, inverse)
        weights.append(weight)
        offsets.append(op('sub', rest, _repeat(cx, _center(cx, rest, weight), particles)))
    reference = fields['reference_direction']
    magnitude = _maximum(cx, (op('abs', reference.cols(axis)) for axis in range(3)))
    unit, _ = emit_normalize3(cx, emit_div(cx, reference, math._join(cx, magnitude, magnitude, magnitude)))
    alpha = [emit_div(cx, fields['compliance'].cols(side), op('mul', dt)) for side in range(2)]
    regular = op('mul', *(op('greater', value, zero.rows(0, 1)) for value in alpha))
    multiplier = cx.temp(1, 6)
    cx.issue('fill', multiplier, multiplier, 0.)
    points = op('copy', prediction)
    if iterations:
        start = len(cx.ops)
        borrowed = _live(cx)
        _, _, constraint, gradient, fitted = _linearize(cx, points, weights, offsets, count, unit)
        matrix, weighted, active = _response(cx, gradient, inv_mass, fitted, False)
        rhs = []
        for row in range(6):
            softness = alpha[row // 3]
            matrix[row][row] = op('add', matrix[row][row], softness)
            rhs.append(op('neg', op('add', constraint.cols(row), op('mul', softness, multiplier.cols(row)))))
        change = _solve(cx, matrix, rhs, regular)
        correction = []
        for row, value in enumerate(change):
            delta = cx.select(active, value, 0.)
            cx.issue('add', multiplier.cols(row), multiplier.cols(row), delta)
            correction.append(math._scale(cx, _repeat(cx, delta, particles), weighted.cols(3 * row, 3)))
        updated = op('add', points, _sum(cx, correction))
        update = op('mul_rows', mobile, active)
        for axis in range(3):
            cx.issue('copy_if', points.cols(axis), updated.cols(axis), update)
        _discard(cx, borrowed)
        if iterations > 1:
            cx.ops[start:] = [('project', iterations, tuple(cx.ops[start:]))]
    anchor, direction, constraint, gradient, fitted = _linearize(cx, points, weights, offsets, count, unit)
    _, _, active = _response(cx, gradient, inv_mass, fitted, True)
    velocity = emit_div(cx, op('sub', points, fields['position']), math._join(cx, step, step, step),
                        seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    for axis in range(3):
        cx.issue('copy', velocity.cols(axis), cx.select(mobile, velocity.cols(axis), 0.))
    no_response = cx.temp(1, 1, nl.int32)
    cx.issue('copy', no_response, op('lt', active, .5))
    return prediction, points, velocity, anchor, direction, constraint, multiplier, no_response


def _sweeps(slots, count, stream):
    def body(index):
        conv.execute_ops(slots, stream)

    nl.fori_loop(0, count, body, unroll=False)


def _execute(slots, ops):
    for instruction in ops:
        if instruction[0] == 'sweeps':
            _sweeps(slots, instruction[1], instruction[2])
        else:
            conv.execute_ops(slots, (instruction,))


def _project(slots, count, stream):
    def body(index):
        _execute(slots, stream)

    nl.fori_loop(0, count, body, unroll=False)


def build(m, G=1):
    """Specialize only on particle count and projection count, not on particle states."""
    particles, iterations = m
    if particles < 1 or iterations < 0:
        raise ValueError('expected particles and nonnegative iterations')
    cx = conv.Context(G)
    layouts = ((1, 1), (particles, 3), (particles, 3), (particles, 3), (particles, 1), (particles, 3),
               (2, particles), (particles, 1), (particles, 1), (2, 3), (2, 3), (1, 2))
    for name, shape in zip(BINDING.reads, layouts, strict=True):
        dtype = nl.int32 if name in ('membership', 'valid', 'fixed') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, m))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layouts) + len(outputs)

    @nki.jit
    def joint_kernel(timestep, position, velocity, acceleration, mass, rest_position, membership, fixed, valid,
                     local_anchor, reference_direction, compliance):
        inputs = (timestep, position, velocity, acceleration, mass, rest_position, membership, fixed, valid,
                  local_anchor, reference_direction, compliance)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        for instruction in ops:
            if instruction[0] == 'project':
                _project(slots, instruction[1], instruction[2])
            else:
                _execute(slots, (instruction,))
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(layouts)])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       joint_kernel, shapes[:len(layouts)], types)


def bind(timestep, position, velocity, acceleration, mass, rest_position, membership, fixed, valid, local_anchor,
         reference_direction, compliance, iterations):
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or any(
            field.shape != position.shape for field in (velocity, acceleration, rest_position)):
        raise ValueError('expected matching (E,P,3) particle vectors')
    nenv, particles = position.shape[:2]
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, mass, rest_position,
                                                    local_anchor, reference_direction, compliance)):
        raise TypeError('expected float32 inputs')
    if membership.shape != (2, particles) or any(mask.dtype != np.bool_ for mask in (fixed, valid, membership)):
        raise ValueError('expected boolean masks and (2,P) membership')
    if any(field.shape != (nenv, particles) for field in (mass, fixed, valid)):
        raise ValueError('expected (E,P) masses and masks')
    if compliance.shape != (nenv, 2) or any(
            field.shape != (nenv, 2, 3) for field in (local_anchor, reference_direction)):
        raise ValueError('expected two joint frames and compliances per environment')
    if (valid & (~np.isfinite(mass) | (mass <= 0))).any() or not (np.isfinite(compliance) & (compliance >= 0)).all():
        raise ValueError('expected positive masses and nonnegative compliance')
    if not (np.isfinite(local_anchor).all() and np.isfinite(reference_direction).all()
            and (reference_direction != 0).any(axis=-1).all()):
        raise ValueError('expected finite anchors and finite nonzero directions')
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(dt, (nenv,)), position=position, velocity=velocity,
                           acceleration=acceleration, mass=mass, rest_position=rest_position, fixed=fixed, valid=valid,
                           membership=np.broadcast_to(membership, (nenv, 2, particles)), local_anchor=local_anchor,
                           reference_direction=reference_direction, compliance=compliance)
    return (particles, int(iterations)), data


def run(kernel, data, launch):
    batches = [launch(*args) for args in kernel.batches(data)]
    particles = data.position.shape[1]
    tails = [(particles, 3)] * 3 + [(2, 3)] * 2 + [(6,)] * 2 + [()]
    fields = [np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
              for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)]
    fields[-1] = fields[-1].astype(bool)
    return ClusterJoint(*fields)


def pbd_cluster_joint(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    kernel = build(model)
    return run(kernel, data, kernel.simulate_batch)
