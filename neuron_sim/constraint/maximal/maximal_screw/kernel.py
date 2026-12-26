"""One maximal-coordinate screw pair per lane, with signed lead per turn."""

from math import tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('maximal_screw',
                  ('xpos', 'xquat', 'local_anchor', 'local_axis', 'lead', 'reference', 'previous_angle',
                   'velocity', 'omega', 'inv_inertia', 'inv_mass', 'beta', 'dt', 'valid'),
                  ('anchors', 'axes', 'displacement', 'angle', 'error', 'relative_velocity', 'bias',
                   'response', 'impulse', 'velocity', 'omega', 'no_response'))
_EPS = 2.**-23


def _row(tile, index):
    return tile.rows(index, 1)


def _stack(cx, *rows):
    result = cx.temp(len(rows), rows[0].shape[1])
    for index, row in enumerate(rows):
        cx.issue('copy', _row(result, index), row)
    return result


def _broadcast(cx, scalar, rows, width):
    ones = cx.temp(rows, width)
    cx.issue('fill', ones, ones, 1.)
    result = _scale(cx, ones, scalar)
    cx.release(ones)
    return result


def _scale(cx, matrix, scalar):
    rows, width = matrix.shape
    result = cx.temp(rows, width)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, result, rows, width, width, 1),
                  _chol._pattern(cx, matrix, rows, width, cx.shapes[matrix.slot][-1], 1),
                  _chol._pattern(cx, scalar, rows, width, 0, 0))
    return result


def _gram(cx, left, right):
    """All row dot products via broadcast outer products, including off-diagonals."""
    rows, width = left.shape
    cols = right.shape[0]
    result = cx.temp(rows, cols)
    scratch = cx.temp(rows, cols)
    for index in range(width):
        target = scratch if index else result
        _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, target, rows, cols, cols, 1),
                      _chol._pattern(cx, left.cols(index), rows, cols, width, 0),
                      _chol._pattern(cx, right.cols(index), rows, cols, 0, width))
        if index:
            cx.issue('add', result, result, scratch)
    cx.release(scratch)
    return result


def _project(cx, rows, impulse):
    products = cx.temp(3, 5)
    result = cx.temp(1, 3)
    pattern = _chol._pattern(cx, products, 3, 5, 5, 1)
    _chol._binary(cx, 'broadcast_mul', pattern, _chol._pattern(cx, rows, 3, 5, 1, 3),
                  _chol._pattern(cx, impulse, 3, 5, 0, 1))
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, result, 3, 1, 1, 0), pattern, None)
    cx.release(products)
    return result


def _trace(cx, matrix):
    size = matrix.shape[0]
    result = cx.temp(1, 1)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, result, 1, 1, 1, 1),
                  _chol._pattern(cx, matrix, 1, size, 0, size + 1), None)
    return result


def _normalize_trace(cx, matrix):
    trace = _trace(cx, matrix)
    zero = cx.binary('le', trace, 0.)
    one = cx.binary('fill', trace, 1.)
    cx.issue('copy_if', trace, one, zero)
    inverse = emit_recip(cx, trace)
    result = _scale(cx, matrix, inverse)
    _math._release(cx, trace, zero, one, inverse)
    return result


def _shifted(cx, matrix):
    """Test A - n*eps*lambda_max*I via trace-normalized symmetric powers."""
    power = _normalize_trace(cx, matrix)
    for _ in range(16):
        square = _gram(cx, power, power)
        cx.release(power)
        power = _normalize_trace(cx, square)
        cx.release(square)
    product = _gram(cx, matrix, power)
    radius = _trace(cx, product)
    _math._release(cx, product, power)
    size = matrix.shape[0]
    shift = cx.binary('scale', radius, size * _EPS)
    result = cx.binary('copy', matrix)
    for index in range(size):
        diagonal = _row(result, index).cols(index)
        cx.issue('sub', diagonal, diagonal, shift)
    return result


def _positive_definite(cx, shifted):
    """Stop a failed lane before the regularized pivot can amplify its trailing block."""
    size = shifted.shape[0]
    passed = cx.temp(1, 1)
    cx.issue('fill', passed, passed, 1.)
    zero = cx.binary('fill', passed, 0.)
    empty = cx.binary('fill', shifted, 0.)

    def guard(column, matrix):
        index = column + 1
        if index < size:
            positive = cx.binary('greater', _row(matrix, index).cols(index), zero)
            cx.issue('mul', passed, passed, positive)
            failed = cx.binary('le', passed, 0.)
            mask = _broadcast(cx, failed, size, size)
            cx.issue('copy_if', matrix, empty, mask)
            _math._release(cx, positive, failed, mask)

    guard(-1, shifted)
    inverse, failed = _chol.emit_factor(cx, shifted, after_column=guard)
    _math._release(cx, shifted, inverse, failed, zero, empty)
    return passed


def _second_direction(cx, shifted):
    """A positive leading pivot leaves a second direction iff the Schur block has a positive eigenvalue."""
    matrix = _normalize_trace(cx, shifted)
    pivot = _row(matrix, 0).cols(0)
    chosen = matrix
    for index in (1, 2):
        diagonal = _row(matrix, index).cols(index)
        larger = cx.binary('greater', diagonal, pivot)
        order = (index, (index + 1) % 3, (index + 2) % 3)
        rotated = _stack(cx, *(_math._join(cx, *(_row(matrix, row).cols(col) for col in order)) for row in order))
        chosen = cx.select(_broadcast(cx, larger, 3, 3), rotated, chosen)
        pivot = _row(chosen, 0).cols(0)
    edge = _row(chosen, 0).cols(1, 2)
    products = _scale(cx, edge, edge.cols(0))
    top = cx.binary('sub', _scale(cx, _row(chosen, 1).cols(1, 2), pivot), products)
    bottom = cx.binary('sub', cx.binary('mul', _row(chosen, 2).cols(2), pivot),
                       cx.binary('mul', edge.cols(1), edge.cols(1)))
    trace = cx.binary('add', top.cols(0), bottom)
    indefinite = cx.binary('greater', cx.binary('mul', top.cols(1), top.cols(1)), cx.binary('mul', top.cols(0), bottom))
    return cx.select(cx.binary('le', trace, 0.), indefinite, 1.)


def _rank(cx, inertia):
    shifted = _shifted(cx, inertia)
    trace = _trace(cx, inertia)
    positive = cx.binary('greater', trace, cx.binary('fill', trace, 0.))
    second = _second_direction(cx, shifted)
    third = _positive_definite(cx, shifted)
    return cx.binary('add', positive, cx.binary('add', second, third)), positive


def _frame(cx, axis, quat):
    unit, length = emit_normalize3(cx, axis)
    use_y = cx.binary('lt', cx.binary('abs', unit.cols(1)), 0.5)
    seed = _math._join(cx, cx.binary('fill', use_y, 0.), use_y, cx.binary('le', use_y, 0.))
    projection = _math._scale(cx, _math.emit_dot3(cx, unit, seed), unit)
    tangent, _ = emit_normalize3(cx, cx.binary('sub', seed, projection))
    frame = (tangent, _math.emit_cross(cx, unit, tangent), unit)
    return tuple(_math.emit_rotate(cx, vector, quat) for vector in frame), cx.binary('ge', length, 1e-15)


def _angle(cx, first, second, previous):
    sine = cx.binary('sub', _math.emit_dot3(cx, first[1], second[0]), _math.emit_dot3(cx, first[0], second[1]))
    cosine = cx.binary('add', _math.emit_dot3(cx, first[0], second[0]), _math.emit_dot3(cx, first[1], second[1]))
    principal = emit_atan2(cx, sine, cosine)
    turns = cx.binary('scale', cx.binary('sub', previous, principal), 1 / tau)
    cx.issue('offset', turns, turns, 0.5)
    integer = cx.temp(1, 1, nl.int32)
    cx.issue('copy', integer, turns)
    rounded = cx.binary('copy', integer)
    whole = cx.binary('sub', rounded, cx.binary('greater', rounded, turns))
    finite = cx.binary('lt', cx.binary('abs', turns), 2.**23)
    return cx.binary('add', principal, cx.binary('scale', cx.select(finite, whole, turns), tau))


def _solve(cx, response, active, error, relative, beta, dt):
    full_rank = _positive_definite(cx, _shifted(cx, response))
    cx.issue('mul', active, active, full_rank)
    identity = cx.binary('fill', response, 0.)
    for index in range(5):
        entry = _row(identity, index).cols(index)
        cx.issue('fill', entry, entry, 1.)
    lower = cx.select(_broadcast(cx, active, 5, 5), response, identity)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('mul', active, active, cx.binary('le', failed, 0.))
    gain = cx.select(active, cx.binary('mul', beta, emit_recip_or(cx, dt, active, 0.)), 0.)
    mask = _broadcast(cx, active, 5, 1)
    bias = _scale(cx, error, gain)
    rhs = cx.select(mask, cx.binary('neg', cx.binary('add', relative, bias)), 0.)
    _chol.emit_solve(cx, lower, inverse, rhs)
    return bias, cx.select(mask, rhs, 0.)


def emit(cx, xpos, xquat, local_anchor, local_axis, lead, reference, previous_angle, velocity, omega,
         inv_inertia, inv_mass, beta, dt, valid):
    """Borrow raw pair ports and return twelve resident result tiles."""
    owned_before = set(range(len(cx.shapes))) - cx.free
    frames, arms = [], []
    active = cx.binary('copy', valid)
    for side in range(2):
        quat = _row(xquat, side)
        arms.append(_math.emit_rotate(cx, _row(local_anchor, side), quat))
        frame, ok = _frame(cx, _row(local_axis, side), quat)
        frames.append(frame)
        cx.issue('mul', active, active, ok)
    first, second = frames
    anchors = cx.binary('add', xpos, _stack(cx, *arms))
    separation = cx.binary('sub', _row(anchors, 1), _row(anchors, 0))
    axes = _stack(cx, first[2], second[2])
    angle = _angle(cx, first, second, previous_angle)
    pitch = cx.binary('scale', lead, 1 / tau)
    offsets = [_math.emit_dot3(cx, vector, separation) for vector in first]
    rotation = [_math.emit_dot3(cx, vector, second[2]) for vector in first]
    gap = cx.binary('sub', offsets[2], cx.binary('mul', pitch, cx.binary('sub', angle, reference)))
    error = _stack(cx, *offsets[:2], *rotation[:2], gap)
    aligned = cx.binary('greater', rotation[2], cx.binary('fill', lead, _EPS**0.5))
    cx.issue('mul', active, active, aligned)
    factor = emit_recip_or(cx, cx.binary('offset', rotation[2], 1.), aligned, 1.)
    twist = _scale(cx, cx.binary('add', first[2], second[2]), factor)
    correction = _scale(cx, twist, pitch)
    zero = cx.binary('fill', separation, 0.)
    linear = _stack(cx, *first[:2], zero, zero, first[2])
    align_rows = [_math.emit_cross(cx, second[2], vector) for vector in first[:2]]
    cx.issue('add', arms[0], arms[0], separation)
    mass = cx.binary('add', inv_mass.cols(0), inv_mass.cols(1))
    dofs = cx.binary('scale', cx.binary('greater', mass, cx.binary('fill', mass, 0.)), 3.)
    angular, speeds, contributions, rotatable = [], [], [], []
    for side in range(2):
        moments = [_math.emit_cross(cx, arms[side], vector) for vector in first]
        last = cx.binary('sub', moments[2], correction)
        rows = _stack(cx, *moments[:2], *align_rows, last)
        angular.append(rows)
        speeds.append(cx.binary('add', _gram(cx, linear, _row(velocity, side)), _gram(cx, rows, _row(omega, side))))
        inertia = inv_inertia.rows(3 * side, 3)
        rank, nonzero = _rank(cx, inertia)
        rotatable.append(nonzero)
        cx.issue('add', dofs, dofs, rank)
        contributions.append(_gram(cx, _gram(cx, rows, inertia), rows))
    cx.issue('mul', active, active, cx.binary('ge', dofs, 5.))
    relative = cx.binary('sub', speeds[1], speeds[0])
    response = cx.binary('add', _scale(cx, _gram(cx, linear, linear), mass), cx.binary('add', *contributions))
    bias, impulse = _solve(cx, response, active, error, relative, beta, dt)
    updated, spin = cx.binary('copy', velocity), cx.binary('copy', omega)
    for side in range(2):
        signed = impulse if side else cx.binary('neg', impulse)
        force = _project(cx, linear, signed)
        torque = _project(cx, angular[side], signed)
        inertia = _math._join(cx, *(_row(inv_inertia, 3 * side + index) for index in range(3)))
        movable = cx.binary('greater', inv_mass.cols(side), cx.binary('fill', mass, 0.))
        for target, delta, enabled in ((updated, _scale(cx, force, inv_mass.cols(side)), movable),
                                       (spin, _math.emit_mat_vec(cx, inertia, torque), rotatable[side])):
            current = _row(target, side)
            mask = _broadcast(cx, cx.binary('mul', active, enabled), 1, 3)
            cx.issue('copy_if', current, cx.binary('add', current, delta), mask)
    missing = cx.temp(1, 1, nl.int32)
    cx.issue('le', missing, active, 0.)
    results = (anchors, axes, offsets[2], angle, error, relative, bias, response, impulse, updated, spin, missing)
    keep = owned_before | {tile.slot for tile in results}
    for slot in set(range(len(cx.shapes))) - cx.free - keep:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))
    return results


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    ports = ((2, 3), (2, 4), (2, 3), (2, 3), (1, 1), (1, 1), (1, 1), (2, 3), (2, 3),
             (6, 3), (1, 2), (1, 1), (1, 1))
    inputs = [cx.temp(*shape) for shape in ports] + [cx.temp(1, 1, nl.int32)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, lead, reference, previous_angle, velocity, omega,
               inv_inertia, inv_mass, beta, dt, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, local_anchor, local_axis, lead, reference, previous_angle,
                                        velocity, omega, inv_inertia, inv_mass, beta, dt, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * len(ports) + (np.int32,))
