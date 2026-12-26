"""Resident bilateral block PGS with per-lane endpoint routing."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pgs_joint_block', ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'efc_J', 'target', 'efc_active'),
                  ('response', 'no_response', 'impulse', 'cvel', 'residual', 'round_delta'))


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    cx.issue('copy', result.cols(0), column)
    filled = 1
    while filled < width:
        count = min(filled, width - filled)
        cx.issue('copy', result.cols(filled, count), result.cols(0, count))
        filled += count
    return result


def _routes(cx, ids, bodies):
    masks = []
    for body in range(bodies):
        lower = cx.binary('ge', ids, body)
        upper = cx.binary('le', ids, body)
        cx.issue('mul', lower, lower, upper)
        cx.release(upper)
        masks.append(_expand(cx, lower, 9))
        cx.release(lower)
    return masks


def _gather(cx, field, masks, side):
    dest = cx.binary('copy', field.rows(0, 1))
    for body in range(1, len(masks)):
        cx.issue('copy_if', dest, field.rows(body, 1), masks[body].rows(side, 1).cols(0, field.shape[1]))
    return dest


def _assemble(cx, mass, inertia, masks, raw, active, response):
    width = raw.shape[0]
    enabled = _expand(cx, active, 12)
    jac = cx.select(enabled, raw, 0.)
    cx.release(enabled)
    unit = cx.temp(width, 12)
    for side in range(2):
        offset = side * 6
        tensor = _gather(cx, inertia, masks, side)
        weight = _gather(cx, mass, masks, side)
        for row in range(width):
            angular = _math.emit_mat_vec(cx, tensor, jac.rows(row, 1).cols(offset, 3))
            cx.issue('copy', unit.rows(row, 1).cols(offset, 3), angular)
            cx.release(angular)
        weights = _expand(cx, weight, 3)
        cx.issue('mul_rows', unit.cols(offset + 3, 3), jac.cols(offset + 3, 3), weights)
        for tile in (tensor, weight, weights):
            cx.release(tile)
    for col in range(width):
        products = cx.binary('mul_rows', jac, unit.rows(col, 1))
        cx.issue('sum_cols', response.cols(col), products)
        cx.release(products)
    return jac, unit


def _factor(cx, response, active, failed):
    width = active.shape[0]
    work = cx.binary('copy', response)
    cutoff = cx.binary('fill', failed, 0.)
    valid = cx.binary('fill', failed, 0.)
    for axis in range(width):
        diag = work.rows(axis, 1).cols(axis)
        larger = cx.binary('greater', diag, cutoff)
        cx.issue('copy_if', cutoff, diag, larger)
        cx.release(larger)
        cx.issue('add', valid, valid, active.rows(axis, 1))
    cx.issue('scale', cutoff, cutoff, width * 2.**-23)
    cx.issue('ge', valid, valid, 1.)
    for axis in range(width):
        pivot = work.rows(axis, 1).cols(axis)
        enabled = active.rows(axis, 1)
        good = cx.binary('greater', pivot, cutoff)
        cx.issue('mul', good, good, valid)
        cx.issue('copy_if', valid, good, enabled)
        cx.issue('mul', good, good, enabled)
        safe = cx.select(good, pivot, 1.)
        inverse = emit_rsqrt(cx, safe)
        cx.issue('copy', pivot, inverse)
        cx.release(safe)
        for row in range(axis + 1, width):
            entry = work.rows(row, 1).cols(axis)
            cx.issue('mul', entry, entry, good)
            cx.issue('mul', entry, entry, inverse)
            for col in range(axis + 1, row + 1):
                dest = work.rows(row, 1).cols(col)
                term = cx.binary('mul', entry, work.rows(col, 1).cols(axis))
                cx.issue('sub', dest, dest, term)
                cx.release(term)
        cx.release(inverse)
        cx.release(good)
    cx.issue('le', failed, valid, 0.)
    live = cx.binary('mul_rows', active, valid)
    cx.release(valid)
    cx.release(cutoff)
    return work, live


def _solve(cx, lower, delta):
    width = delta.shape[0]
    for reverse in (False, True):
        for row in (reversed(range(width)) if reverse else range(width)):
            dest = delta.rows(row, 1)
            for col in (range(row + 1, width) if reverse else range(row)):
                coeff = lower.rows(max(row, col), 1).cols(min(row, col))
                term = cx.binary('mul', coeff, delta.rows(col, 1))
                cx.issue('sub', dest, dest, term)
                cx.release(term)
            cx.issue('mul', dest, dest, lower.rows(row, 1).cols(row))


def _visit(cx, velocity, masks, jac, unit, lower, live, target, dest, commit):
    pair = cx.temp(1, 12)
    for side in range(2):
        value = _gather(cx, velocity, masks, side)
        cx.issue('copy', pair.cols(side * 6, 6), value)
        cx.release(value)
    terms = cx.binary('mul_rows', jac, pair)
    speed = cx.temp(jac.shape[0], 1)
    cx.issue('sum_cols', speed, terms)
    cx.release(terms)
    left, right = (target, speed) if commit else (speed, target)
    cx.issue('sub', speed, left, right)
    cx.issue('fill', dest, dest, 0.)
    cx.issue('copy_if', dest, speed, live)
    cx.release(speed)
    if commit:
        _solve(cx, lower, dest)
        factors = _expand(cx, dest, 12)
        changes = cx.binary('mul', factors, unit)
        cx.release(factors)
        total = cx.binary('copy', changes.rows(0, 1))
        for row in range(1, dest.shape[0]):
            cx.issue('add', total, total, changes.rows(row, 1))
        cx.release(changes)
        cx.issue('add', pair, pair, total)
        cx.release(total)
        for body, mask in enumerate(masks):
            for side in range(2):
                cx.issue('copy_if', velocity.rows(body, 1), pair.cols(side * 6, 6), mask.rows(side, 1).cols(0, 6))
    cx.release(pair)


def emit(cx, cvel, inv_mass, inv_inertia, body_id, efc_J, target, efc_active, iterations):
    joints = body_id.shape[0] // 2
    rows = target.shape[0]
    width = rows // joints
    response = cx.temp(rows, width)
    failed = cx.temp(joints, 1, nl.int32)
    impulse = cx.binary('fill', target, 0.)
    velocity = cx.binary('copy', cvel)
    residual = cx.temp(rows, 1)
    history = cx.temp(iterations * rows, 1) if iterations else None
    ones = cx.binary('fill', target, 1.)
    active = cx.select(efc_active, ones, 0.)
    cx.release(ones)
    blocks = []
    for joint in range(joints):
        start = joint * width
        masks = _routes(cx, body_id.rows(2 * joint, 2), cvel.shape[0])
        enabled = active.rows(start, width)
        matrix = response.rows(start, width)
        jac, unit = _assemble(cx, inv_mass, inv_inertia, masks, efc_J.rows(start, width), enabled, matrix)
        lower, live = _factor(cx, matrix, enabled, failed.rows(joint, 1))
        blocks.append((masks, jac, unit, lower, live, target.rows(start, width)))
    cx.release(active)
    for step in range(iterations):
        for joint, block in enumerate(blocks):
            delta = history.rows(step * rows + joint * width, width)
            _visit(cx, velocity, *block, delta, True)
            accum = impulse.rows(joint * width, width)
            cx.issue('add', accum, accum, delta)
    for joint, block in enumerate(blocks):
        _visit(cx, velocity, *block, residual.rows(joint * width, width), False)
        for tile in (*block[0], *block[1:-1]):
            cx.release(tile)
    outputs = (response, failed, impulse, velocity, residual)
    return (*outputs, history) if iterations else outputs


def build(m=None, G=1, *, nbody=None, njoint=None, width=None, iterations=None):
    """Specialize dimensions only; all routing and numerical data are dynamic."""
    if m is not None:
        sizes = {key: value if value is not None else getattr(m, key)
                 for key, value in dict(nbody=nbody, njoint=njoint, width=width, iterations=iterations).items()}
        return m.cache((__name__, G, *sizes.values()), lambda: build(G=G, **sizes))
    if not all(type(size) is int for size in (nbody, njoint, width, iterations)) or (
            nbody < 2 or njoint < 1 or width < 1 or iterations < 0):
        raise ValueError('expected at least two bodies, positive block sizes and nonnegative iterations')
    cx = _conv.Context(G)
    rows = njoint * width
    inputs = (cx.temp(nbody, 6), cx.temp(nbody, 1), cx.temp(nbody, 9), cx.temp(2 * njoint, 1, nl.int32),
              cx.temp(rows, 12), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, inv_mass, inv_inertia, body_id, efc_J, target, efc_active):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, inv_mass, inv_inertia, body_id, efc_J, target, efc_active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 3 + (np.int32, np.float32, np.float32, np.int32),
                        output_names=BINDING.writes[:len(outputs)])
