"""Three coupled planar joint rows, one body pair per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('maximal_planar',
                  ('xpos', 'xquat', 'local_anchor', 'local_frame', 'velocity', 'omega', 'inv_inertia',
                   'inv_mass', 'beta', 'dt', 'valid'),
                  ('anchors', 'frame', 'error', 'row_velocity', 'bias', 'response', 'impulse',
                   'velocity', 'omega', 'no_response'))
_INPUTS = ((2, 3), (2, 4), (2, 3), (2, 6), (2, 3), (2, 3), (2, 9), (2, 1), (1, 1), (1, 1), (1, 1))
_OUTPUTS = ((2, 3), (2, 9), (1, 3), (1, 3), (1, 3), (3, 3), (3, 1), (2, 3), (2, 3), (1, 1))
_ANGLE = 2.**-11.5


def _frames(cx):
    fields = cx.fields
    directions = fields['local_frame']
    first, length = emit_normalize3(cx, directions.cols(0, 3))
    second, other_length = emit_normalize3(cx, directions.cols(3, 3))
    normal, sine = emit_normalize3(cx, _math.emit_cross(cx, first, second))
    good = cx.binary('mul', cx.binary('ge', length, 1e-15), cx.binary('ge', other_length, 1e-15))
    cx.issue('mul', good, good, cx.binary('greater', sine, cx.binary('fill', sine, _ANGLE)))
    for index, axis in enumerate((first, _math.emit_cross(cx, normal, first), normal)):
        world = _math.emit_rotate(cx, axis, fields['xquat'])
        for col in range(3):
            target = fields['frame'].cols(3 * index + col)
            cx.issue('fill', target, target, 0.)
            cx.issue('copy_if', target, world.cols(col), good)
        cx.release(world)


def _jacobian(cx):
    fields = cx.fields
    arm = _math.emit_rotate(cx, fields['local_anchor'], fields['xquat'])
    anchors = fields['anchors']
    cx.issue('add', anchors, fields['xpos'], arm)
    gap = cx.binary('sub', anchors.rows(1, 1), anchors.rows(0, 1))
    cx.issue('add', arm.rows(0, 1), arm.rows(0, 1), gap)
    base = fields['frame'].rows(0, 1)
    normal = base.cols(6, 3)
    other = fields['frame'].rows(1, 1).cols(6, 3)
    angular = cx.temp(2, 9)
    for row in range(3):
        direction = base.cols((row - 1) * 3, 3) if row else normal
        error = _math.emit_dot3(cx, direction, other if row else gap)
        cx.issue('copy', fields['error'].cols(row), error)
        cx.release(error)
        if row:
            tilt = _math.emit_cross(cx, other, direction)
        for end in range(2):
            axis = tilt if row else _math.emit_cross(cx, arm.rows(end, 1), normal)
            cx.issue('copy', angular.rows(end, 1).cols(3 * row, 3), axis)
    rates = _math.emit_mat_vec(cx, angular, fields['omega'])
    for end in range(2):
        linear = _math.emit_dot3(cx, normal, fields['velocity'].rows(end, 1))
        rate = rates.rows(end, 1).cols(0)
        cx.issue('add', rate, rate, linear)
    cx.issue('sub', fields['row_velocity'], rates.rows(1, 1), rates.rows(0, 1))
    weighted = _math.emit_mat_mat(cx, angular, fields['inv_inertia'])
    blocks = _math.emit_mat_mat(cx, weighted, _math.emit_mat_t(cx, angular))
    response = fields['response']
    for row in range(3):
        block = blocks.cols(3 * row, 3)
        cx.issue('add', response.rows(row, 1), block.rows(0, 1), block.rows(1, 1))
    mass = fields['inv_mass']
    total = cx.binary('add', mass.rows(0, 1), mass.rows(1, 1))
    entry = response.rows(0, 1).cols(0)
    cx.issue('add', entry, entry, cx.binary('mul', total, _math.emit_dot3(cx, normal, normal)))
    return angular, normal, _math.emit_dot3(cx, normal, other)


def _cutoff(cx, matrix):
    """Bisect the largest eigenvalue via positive definiteness of xI - A."""
    diag = [matrix.rows(row, 1).cols(row) for row in range(3)]
    lower = cx.binary('fill', diag[0], 0.)
    for value in diag:
        cx.issue('copy_if', lower, value, cx.binary('greater', value, lower))
    scale = lower
    inverse = emit_recip_or(cx, scale, cx.binary('greater', scale, cx.binary('fill', scale, 0.)), 1.)
    diag = [cx.binary('mul', value, inverse) for value in diag]
    lower = cx.binary('fill', scale, 1.)
    upper = cx.binary('fill', scale, 3.)
    edge = [matrix.rows(row, 1).cols(col) for row, col in ((2, 1), (2, 0), (1, 0))]
    edge = [cx.binary('mul', value, inverse) for value in edge]
    squares = [cx.binary('mul', value, value) for value in edge]
    triple = cx.binary('mul', cx.binary('mul', *edge[:2]), edge[2])
    cx.issue('scale', triple, triple, 2.)
    for _ in range(24):
        middle = cx.binary('add', lower, upper)
        cx.issue('scale', middle, middle, .5)
        offsets = [cx.binary('sub', middle, value) for value in diag]
        minor = cx.binary('mul', *offsets[:2])
        cx.issue('sub', minor, minor, squares[2])
        det = cx.binary('mul', minor, offsets[2])
        cx.issue('sub', det, det, triple)
        for index in range(2):
            term = cx.binary('mul', offsets[index], squares[index])
            cx.issue('sub', det, det, term)
            cx.release(term)
        below = cx.binary('le', minor, 0.)
        test = cx.binary('le', det, 0.)
        cx.issue('add', below, below, test)
        cx.issue('copy_if', lower, middle, below)
        cx.issue('le', test, below, 0.)
        cx.issue('copy_if', upper, middle, test)
        for tile in (*offsets, middle, minor, det, below, test):
            cx.release(tile)
    return cx.binary('scale', cx.binary('mul', lower, scale), 3 * 2.**-23)


def _solve(cx, alignment):
    fields = cx.fields
    response = fields['response']
    cutoff = _cutoff(cx, response)
    lower = cx.binary('copy', response)
    for row in range(3):
        pivot = lower.rows(row, 1).cols(row)
        cx.issue('sub', pivot, pivot, cutoff)
    _, singular = _chol.emit_factor(cx, lower)
    active = cx.binary('greater', alignment, cx.binary('fill', alignment, _ANGLE))
    cx.issue('mul', active, active, cx.binary('le', singular, 0.))
    active = cx.select(fields['valid'], active, 0.)
    for row in range(3):
        for col in range(3):
            cell = lower.rows(row, 1).cols(col)
            cx.issue('fill', cell, cell, float(row == col))
            cx.issue('copy_if', cell, response.rows(row, 1).cols(col), active)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('mul', active, active, cx.binary('le', failed, 0.))
    cx.issue('le', fields['no_response'], active, 0.)
    gain = emit_div(cx, cx.select(active, fields['beta'], 0.), cx.select(active, fields['dt'], 1.))
    rhs = fields['impulse']
    for row in range(3):
        bias = fields['bias'].cols(row)
        cx.issue('mul', bias, gain, fields['error'].cols(row))
        value = cx.binary('sub', cx.binary('neg', fields['row_velocity'].cols(row)), bias)
        target = rhs.rows(row, 1)
        cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, value, active)
    _chol.emit_solve(cx, lower, inverse, rhs)
    return active


def emit(cx, model, constants):
    resident = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    _frames(cx)
    angular, normal, alignment = _jacobian(cx)
    active = _solve(cx, alignment)
    pair = cx.temp(2, 3)
    for row in range(3):
        value = fields['impulse'].rows(row, 1)
        cx.issue('neg', pair.rows(0, 1).cols(row), value)
        cx.issue('copy', pair.rows(1, 1).cols(row), value)
    force = cx.temp(2, 3)
    for end in range(2):
        cx.issue('copy', force.rows(end, 1), normal)
    for col in range(3):
        cx.issue('mul', force.cols(col), force.cols(col), pair.cols(0))
    velocity = _math.emit_scale_add(cx, fields['velocity'], fields['inv_mass'], force)
    torque = _math.emit_mat_t_vec(cx, angular, pair)
    spin = cx.binary('add', fields['omega'], _math.emit_mat_vec(cx, fields['inv_inertia'], torque))
    for name, updated, weight in (('velocity', velocity, fields['inv_mass']), ('omega', spin, fields['inv_inertia'])):
        magnitude = cx.binary('abs', weight)
        total = cx.temp(2, 1)
        cx.issue('sum_cols', total, magnitude)
        moving = cx.binary('greater', total, cx.binary('fill', total, 0.))
        cx.issue('mul_rows', moving, moving, active)
        for col in range(3):
            cx.issue('copy_if', fields[name].cols(col), updated.cols(col), moving)
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads + BINDING.writes, _INPUTS + _OUTPUTS, strict=True):
        if name not in cx.fields:
            dtype = nl.int32 if name in ('valid', 'no_response') else nl.float32
            cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def planar(xpos, xquat, local_anchor, local_frame, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (xpos, xquat, local_anchor, local_frame, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9])

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        planar, shapes[:len(BINDING.reads)], (np.float32,) * 10 + (np.int32,))
