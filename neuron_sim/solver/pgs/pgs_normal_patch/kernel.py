"""Resident frictionless patch PGS on standalone, dynamic contact ports."""

from itertools import combinations

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pgs_normal_patch', ('body_id', 'normal', 'arm', 'valid', 'cvel', 'inv_mass', 'inv_inertia'),
                  ('impulse', 'cvel', 'active', 'residual'))
EPS = 2.**-23


def _assemble(cx, body_id, normal, arm, valid, mass, inertia):
    count, bodies = normal.shape[0], mass.shape[0]
    jac = cx.temp(count, 6 * bodies)
    response = cx.temp(*jac.shape)
    ends = []
    for side in range(2):
        torque = _math.emit_cross(cx, arm.cols(3 * side, 3), normal)
        motion = _math._join(cx, torque, normal)
        cx.release(torque)
        ends.append(motion)
    ones = cx.binary('fill', valid, 1.)
    matrix_ones = cx.temp(count, 9)
    cx.issue('fill', matrix_ones, matrix_ones, 1.)
    for body in range(bodies):
        row = jac.cols(6 * body, 6)
        cx.issue('fill', row, row, 0.)
        for side, motion in enumerate(ends):
            ids = body_id.cols(side)
            match = cx.binary('ge', ids, body)
            below = cx.binary('lt', ids, body + 1)
            cx.issue('mul', match, match, below)
            cx.release(below)
            mask = cx.select(valid, match, 0.)
            cx.release(match)
            for col in range(6):
                part = cx.select(mask, motion.cols(col), 0.)
                cx.issue('sub' if side == 0 else 'add', row.cols(col), row.cols(col), part)
                cx.release(part)
            cx.release(mask)
        tensor = cx.binary('mul_rows', matrix_ones, inertia.rows(body, 1))
        spin = _math.emit_mat_vec(cx, tensor, row.cols(0, 3))
        cx.release(tensor)
        cx.issue('copy', response.cols(6 * body, 3), spin)
        cx.release(spin)
        weight = cx.binary('mul_rows', ones, mass.rows(body, 1))
        for col in range(3, 6):
            cx.issue('mul', response.cols(6 * body + col), row.cols(col), weight)
        cx.release(weight)
    _math._release(cx, *ends, matrix_ones, ones)
    return jac, response


def _project(cx, rows, vector):
    terms = cx.binary('mul_rows', rows, vector)
    result = cx.temp(rows.shape[0], 1)
    cx.issue('sum_cols', result, terms)
    cx.release(terms)
    return result


def _factor(cx, block, live, support):
    size = len(support)
    first = support[0]
    ok = cx.binary('copy', live.rows(first, 1))
    if size == 1:
        safe = cx.select(ok, block.rows(first, 1).cols(first), 1.)
        inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
        cx.release(safe)
        return ok, inverse, None
    lower = cx.temp(size, size)
    for index, row in enumerate(support):
        if index:
            cx.issue('mul', ok, ok, live.rows(row, 1))
        for offset, col in enumerate(support):
            cx.issue('copy', lower.rows(index, 1).cols(offset), block.rows(row, 1).cols(col))
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('greater', ok, ok, failed)
    cx.release(failed)
    for index, row in enumerate(support):
        pivot = cx.binary('mul', lower.rows(index, 1).cols(index))
        cutoff = cx.binary('scale', block.rows(row, 1).cols(row), EPS)
        cx.issue('greater', pivot, pivot, cutoff)
        cx.issue('mul', ok, ok, pivot)
        _math._release(cx, pivot, cutoff)
    return ok, inverse, lower


def _solve(cx, block, bias, live, factors):
    width = bias.shape[0]
    result = cx.binary('fill', bias, 0.)
    zero = cx.binary('fill', bias, 0.)
    closing = cx.binary('lt', bias, 0.)
    cx.issue('mul', closing, closing, live)
    pending = cx.binary('copy', closing.rows(0, 1))
    for row in range(1, width):
        flag = closing.rows(row, 1)
        cx.issue('copy_if', pending, flag, flag)
    cx.release(closing)
    for support, (independent, inverse, lower) in factors.items():
        size = len(support)
        trial = cx.temp(size, 1)
        for index, row in enumerate(support):
            cx.issue('neg', trial.rows(index, 1), bias.rows(row, 1))
        if lower is None:
            cx.issue('mul', trial, trial, inverse)
        else:
            _chol.emit_solve(cx, lower, inverse, trial)
        accept = cx.binary('mul', pending, independent)
        positive = cx.binary('greater', trial, zero.rows(0, size))
        for index in range(size):
            cx.issue('mul', accept, accept, positive.rows(index, 1))
        cx.release(positive)
        for row in range(width):
            if row in support:
                continue
            free = bias.rows(row, 1)
            speed = cx.binary('fill', free, 0.)
            scale = cx.binary('fill', free, 0.)
            for index, col in enumerate(support):
                term = cx.binary('mul', block.rows(row, 1).cols(col), trial.rows(index, 1))
                cx.issue('add', speed, speed, term)
                cx.issue('abs', term, term)
                cx.issue('add', scale, scale, term)
                cx.release(term)
            cx.issue('add', speed, free, speed)
            magnitude = cx.binary('abs', free)
            cx.issue('add', scale, magnitude, scale)
            cx.release(magnitude)
            cx.issue('scale', scale, scale, -size * EPS)
            cx.issue('greater', scale, scale, speed)
            cx.issue('mul', scale, scale, live.rows(row, 1))
            cx.issue('greater', accept, accept, scale)
            _math._release(cx, speed, scale)
        for index, row in enumerate(support):
            cx.issue('copy_if', result.rows(row, 1), trial.rows(index, 1), accept)
        cx.issue('sub', pending, pending, accept)
        _math._release(cx, accept, trial)
    _math._release(cx, pending, zero)
    return result


def emit(cx, body_id, normal, arm, valid, cvel, inv_mass, inv_inertia, width, iterations):
    """Borrow flattened patch rows and one contiguous spatial-velocity row."""
    jac, response = _assemble(cx, body_id, normal, arm, valid, inv_mass, inv_inertia)
    velocity = cx.binary('copy', cvel)
    impulse = cx.binary('fill', valid, 0.)
    live = cx.temp(*valid.shape)
    blocks = []
    for start in range(0, normal.shape[0], width):
        rows = jac.rows(start, width)
        block = cx.temp(width, width)
        for col in range(width):
            column = _project(cx, rows, response.rows(start + col, 1))
            cx.issue('copy', block.cols(col), column)
            cx.issue('greater', live.rows(start + col, 1), column.rows(col, 1), impulse.rows(start + col, 1))
            cx.release(column)
        mask = live.rows(start, width)
        factors = {}
        if iterations:
            for size in range(1, width + 1):
                for support in combinations(range(width), size):
                    factors[support] = _factor(cx, block, mask, support)
        blocks.append((start, block, factors))
    for _ in range(iterations):
        for start, block, factors in blocks:
            old = impulse.rows(start, width)
            bias = _project(cx, jac.rows(start, width), velocity)
            previous = cx.temp(1, width)
            for row in range(width):
                cx.issue('copy', previous.cols(row), old.rows(row, 1))
            contribution = _project(cx, block, previous)
            cx.issue('sub', bias, bias, contribution)
            _math._release(cx, previous, contribution)
            new = _solve(cx, block, bias, live.rows(start, width), factors)
            cx.release(bias)
            delta = cx.binary('sub', new, old)
            cx.issue('copy', old, new)
            cx.release(new)
            change = cx.temp(*velocity.shape)
            for row in range(width):
                term = cx.temp(*velocity.shape)
                _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, term, 1, term.shape[1], 0, 1),
                              _chol._pattern(cx, response.rows(start + row, 1), 1, term.shape[1], 0, 1),
                              _chol._pattern(cx, delta.rows(row, 1), 1, term.shape[1], 0, 0))
                if row:
                    cx.issue('add', change, change, term)
                else:
                    cx.issue('copy', change, term)
                cx.release(term)
            moved = cx.binary('mask_bits', change, 0x7fffffff)
            cx.issue('add', change, velocity, change)
            cx.issue('copy_if', velocity, change, moved)
            _math._release(cx, change, delta, moved)
    for _, block, factors in blocks:
        cx.release(block)
        for tiles in factors.values():
            for tile in tiles:
                if tile is not None:
                    cx.release(tile)
    cx.release(response)
    speed = _project(cx, jac, velocity)
    residual = cx.select(live, speed, 0.)
    active = cx.temp(*valid.shape, nl.int32)
    cx.issue('fill', speed, speed, 0.)
    cx.issue('greater', active, impulse, speed)
    _math._release(cx, speed, jac, live)
    return impulse, velocity, active, residual


def build(m=None, G=1, *, bodies, patches, width, iterations):
    """Specialize only the capacities and sweep budget, not contact topology."""
    if any(type(value) is not int or value < 0 for value in (bodies, patches, width, iterations)) or not bodies:
        raise ValueError('expected positive bodies and nonnegative patches, width and iterations')
    if m is not None:
        return m.cache((__name__, G, bodies, patches, width, iterations),
                       lambda: build(G=G, bodies=bodies, patches=patches, width=width, iterations=iterations))
    cx = _conv.Context(G)
    count = patches * width
    if not count:
        shape = (128, G, 1, 6 * bodies)

        @nki.jit
        def empty(cvel):
            tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=cvel)
            nisa.dma_copy(dst=out, src=tile)
            return out

        cx.temp(1, 6 * bodies)
        cx.instructions['DMA'] = 2
        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            empty, (shape,), input_names=('cvel',), output_names=('cvel',))
    inputs = (cx.temp(count, 2, nl.int32), cx.temp(count, 3), cx.temp(count, 6), cx.temp(count, 1, nl.int32),
              cx.temp(1, 6 * bodies), cx.temp(bodies, 1), cx.temp(bodies, 9))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, width, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(body_id, normal, arm, valid, cvel, inv_mass, inv_inertia):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((body_id, normal, arm, valid, cvel, inv_mass, inv_inertia)):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.int32, np.float32, np.float32, np.int32,
                                                       np.float32, np.float32, np.float32))
