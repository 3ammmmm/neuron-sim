"""Resident, fixed-round block PGS for shared friction patches."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pgs_patch', ('cvel', 'jac', 'response', 'valid', 'patch_id', 'normal_impulse', 'friction'),
                  ('impulse', 'used', 'cvel'))


def _sum_slots(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for slot in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(slot, 1))
    return total


def _squared(cx, pairs):
    squares = cx.binary('mul', pairs, pairs)
    point = cx.binary('add', squares.cols(0), squares.cols(1))
    cx.release(squares)
    total = _sum_slots(cx, point)
    cx.release(point)
    return total


def _inverse_length(cx, squared):
    positive = cx.binary('ge', squared, 2.**-149)
    safe = cx.select(positive, squared, 1.)
    cx.release(positive)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    return inverse


def _prepare(cx, jac, response, valid, patch_id, normal, friction):
    count, pair_width = jac.shape
    width = pair_width // 2
    diagonal = cx.temp(count, 2)
    products = cx.binary('mul', jac, response)
    for axis in range(2):
        cx.issue('sum_cols', diagonal.cols(axis), products.cols(axis * width, width))
    cx.release(products)
    zero = cx.binary('fill', normal, 0.)
    live = cx.binary('greater', diagonal.cols(0), zero)
    second = cx.binary('greater', diagonal.cols(1), zero)
    cx.issue('mul', live, live, second)
    cx.release(second)
    eligible = cx.select(valid, live, 0.)
    cx.release(live)
    positive = cx.binary('greater', normal, zero)
    cx.release(zero)
    load = cx.select(positive, normal, 0.)
    cx.release(positive)
    patches = []
    for index in range(friction.shape[0]):
        members = cx.binary('ge', patch_id, index)
        below = cx.binary('lt', patch_id, index + 1)
        cx.issue('mul', members, members, below)
        cx.release(below)
        cx.issue('mul', members, members, eligible)
        contributions = cx.select(members, load, 0.)
        radius = _sum_slots(cx, contributions)
        cx.release(contributions)
        cx.issue('mul', radius, radius, friction.rows(index, 1))
        patches.append((members, radius))
    cx.release(load)
    safe = cx.binary('fill', diagonal, 1.)
    for axis in range(2):
        cx.issue('copy_if', safe.cols(axis), diagonal.cols(axis), eligible)
    cx.release(eligible)
    cx.release(diagonal)
    inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
    cx.release(safe)
    return inverse, patches


def _project(cx, velocity, jac, inverse, impulse, members, radius):
    width = velocity.shape[1]
    trial = cx.temp(*impulse.shape)
    for axis in range(2):
        products = cx.binary('mul_rows', jac.cols(axis * width, width), velocity)
        slip = cx.temp(*members.shape)
        cx.issue('sum_cols', slip, products)
        cx.release(products)
        cx.issue('mul', slip, slip, inverse.cols(axis))
        cx.issue('sub', slip, impulse.cols(axis), slip)
        dest = trial.cols(axis)
        cx.issue('fill', dest, dest, 0.)
        cx.issue('copy_if', dest, slip, members)
        cx.release(slip)
    squared = _squared(cx, trial)
    factor = _inverse_length(cx, squared)
    cx.release(squared)
    cx.issue('mul', factor, factor, radius)
    outside = cx.binary('lt', factor, 1.)
    scale = cx.select(outside, factor, 1.)
    cx.release(outside)
    cx.release(factor)
    for axis in range(2):
        dest = trial.cols(axis)
        cx.issue('mul_rows', dest, dest, scale)
    cx.release(scale)
    return trial


def _commit(cx, velocity, response, members, impulse, projected):
    delta = cx.binary('sub', projected, impulse)
    for axis in range(2):
        cx.issue('copy_if', impulse.cols(axis), projected.cols(axis), members)
    width = velocity.shape[1]
    changes = cx.temp(members.shape[0], width)
    cx.issue('fill', changes, changes, 0.)
    for col in range(width):
        first = cx.binary('mul', response.cols(col), delta.cols(0))
        second = cx.binary('mul', response.cols(width + col), delta.cols(1))
        cx.issue('add', first, first, second)
        cx.issue('copy_if', changes.cols(col), first, members)
        cx.release(first)
        cx.release(second)
    cx.release(delta)
    for slot in range(changes.shape[0]):
        cx.issue('add', velocity, velocity, changes.rows(slot, 1))
    cx.release(changes)


def emit(cx, cvel, jac, response, valid, patch_id, normal_impulse, friction, iterations):
    """Borrow seven input tiles; return owned impulse, used radius and velocity."""
    impulse = cx.temp(valid.shape[0], 2)
    used = cx.temp(*friction.shape)
    if valid.shape[0]:
        cx.issue('fill', impulse, impulse, 0.)
    velocity = cx.binary('copy', cvel)
    if not iterations or not valid.shape[0] or not friction.shape[0]:
        if friction.shape[0]:
            cx.issue('fill', used, used, 0.)
        return impulse, used, velocity
    inverse, patches = _prepare(cx, jac, response, valid, patch_id, normal_impulse, friction)
    for step in range(iterations):
        for index, (members, radius) in enumerate(patches):
            projected = _project(cx, velocity, jac, inverse, impulse, members, radius)
            _commit(cx, velocity, response, members, impulse, projected)
            if step == iterations - 1:
                squared = _squared(cx, projected)
                factor = _inverse_length(cx, squared)
                cx.issue('mul', used.rows(index, 1), squared, factor)
                for tile in (squared, factor, members, radius):
                    cx.release(tile)
            cx.release(projected)
    cx.release(inverse)
    return impulse, used, velocity


def build(m=None, G=1, *, nbody, nslot, npatch, iterations):
    """Specialize capacities and round count, not active contacts or IDs."""
    sizes = nbody, nslot, npatch, iterations
    if any(type(size) is not int or size < 0 for size in sizes) or not nbody:
        raise ValueError('expected positive nbody and nonnegative integer capacities and rounds')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nbody=nbody, nslot=nslot,
                                                          npatch=npatch, iterations=iterations))
    cx = _conv.Context(G)
    width = 6 * nbody
    if not nslot or not npatch:
        shapes = ((128, G, 1, width),)
        names = tuple(name for name, size in zip(BINDING.writes, (nslot, npatch, width), strict=True) if size)
        zero_shapes = tuple((128, G, rows, cols) for rows, cols in ((nslot, 2), (npatch, 1)) if rows)
        cx.temp(1, width)
        for shape in zero_shapes:
            cx.temp(*shape[2:])
        cx.instructions.update(Vector=len(zero_shapes), DMA=1 + len(names))

        @nki.jit
        def empty(cvel):
            result = []
            for shape in zero_shapes:
                zero = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=zero, value=0., engine=nisa.vector_engine)
                out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=zero)
                result.append(out)
            velocity = nl.ndarray(cvel.shape, nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=velocity, src=cvel)
            exit_velocity = nl.ndarray(cvel.shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=exit_velocity, src=velocity)
            result.append(exit_velocity)
            return tuple(result)

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            empty, shapes, input_names=('cvel',), output_names=names)

    inputs = (cx.temp(1, width), cx.temp(nslot, 2 * width), cx.temp(nslot, 2 * width),
              cx.temp(nslot, 1, nl.int32), cx.temp(nslot, 1, nl.int32), cx.temp(nslot, 1), cx.temp(npatch, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, jac, response, valid, patch_id, normal_impulse, friction):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, jac, response, valid, patch_id, normal_impulse, friction)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 3 + (np.int32,) * 2 + (np.float32,) * 2)
