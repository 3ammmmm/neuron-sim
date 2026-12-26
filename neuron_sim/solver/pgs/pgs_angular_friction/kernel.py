"""Fixed-sweep angular PGS on the standalone contact ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pgs_angular_friction',
                  ('cvel', 'inv_inertia', 'body_id', 'frame', 'normal_impulse', 'friction', 'old_impulse', 'valid'),
                  ('impulse', 'change', 'cvel'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _endpoint(cx, ids, valid, inertia):
    masks = []
    tensor = cx.binary('fill', inertia.rows(0, 1), 0.)
    for body in range(inertia.shape[0]):
        lower = cx.binary('ge', ids, body)
        upper = cx.binary('le', ids, body)
        cx.issue('mul', lower, lower, upper)
        cx.release(upper)
        hit = cx.select(valid, lower, 0.)
        cx.release(lower)
        mask = cx.temp(1, 3)
        for col in range(3):
            cx.issue('copy', mask.cols(col), hit)
        cx.release(hit)
        masks.append(mask)
        for start in (0, 3, 6):
            cx.issue('copy_if', tensor.cols(start, 3), inertia.rows(body, 1).cols(start, 3), mask)
    return masks, tensor


def _gather(cx, angular, masks):
    result = cx.binary('fill', angular.rows(0, 1), 0.)
    for body, mask in enumerate(masks):
        cx.issue('copy_if', result, angular.rows(body, 1), mask)
    return result


def _project(cx, previous, correction, bound):
    value = cx.binary('sub', previous, correction)
    negative = cx.binary('neg', bound)
    for left, right, limit in ((value, bound, bound), (negative, value, negative)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', value, limit, outside)
        cx.release(outside)
    cx.release(negative)
    delta = cx.binary('sub', value, previous)
    cx.issue('copy', previous, value)
    cx.release(value)
    return delta


def emit(cx, cvel, inv_inertia, body_id, frame, normal_impulse, friction, old_impulse, valid, iterations):
    """Borrow resident inputs; return new impulse, net change and velocity tiles."""
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    slots = valid.shape[0]
    velocity = cx.binary('copy', cvel)
    angular = velocity.cols(0, 3)
    masks = []
    tensors = [cx.temp(slots, 9) for _ in range(2)]
    for slot in range(slots):
        pair = []
        for side, tensor in enumerate(tensors):
            hits, selected = _endpoint(cx, body_id.rows(slot, 1).cols(side), valid.rows(slot, 1), inv_inertia)
            pair.append(hits)
            cx.issue('copy', tensor.rows(slot, 1), selected)
            cx.release(selected)
        masks.append(pair)

    axes = cx.temp(slots, 9)
    for col in range(9):
        dest = axes.cols(col)
        cx.issue('fill', dest, dest, 0.)
        cx.issue('copy_if', dest, frame.cols(col), valid)
    diagonal = cx.temp(slots, 3)
    response = []
    for axis in range(3):
        direction = axes.cols(3 * axis, 3)
        first, second = (_math.emit_mat_vec(cx, tensor, direction) for tensor in tensors)
        response.append((first, second))
        total = cx.binary('add', first, second)
        mass = _math.emit_dot3(cx, direction, total)
        cx.issue('copy', diagonal.cols(axis), mass)
        cx.release(mass)
        cx.release(total)
    for tensor in tensors:
        cx.release(tensor)
    zero = cx.binary('fill', diagonal, 0.)
    active = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    initial = cx.select(active, old_impulse, 0.)
    impulse = cx.binary('copy', initial)
    safe = cx.select(active, diagonal, 1.)
    cx.release(diagonal)
    inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
    cx.release(safe)
    load = cx.select(valid, normal_impulse, 0.)
    bound = cx.select(active, friction, 0.)
    for axis in range(3):
        cx.issue('mul', bound.cols(axis), load, bound.cols(axis))
    cx.release(load)

    for _ in range(iterations):
        for slot, pair in enumerate(masks):
            first, second = (_gather(cx, angular, hits) for hits in pair)
            for axis, (left, right) in enumerate(response):
                relative = cx.binary('sub', second, first)
                speed = _math.emit_dot3(cx, relative, axes.rows(slot, 1).cols(3 * axis, 3))
                cx.release(relative)
                cx.issue('mul', speed, speed, inverse.rows(slot, 1).cols(axis))
                correction = cx.select(active.rows(slot, 1).cols(axis), speed, 0.)
                cx.release(speed)
                delta = _project(cx, impulse.rows(slot, 1).cols(axis), correction, bound.rows(slot, 1).cols(axis))
                cx.release(correction)
                minus = cx.binary('neg', delta)
                updated = _math.emit_scale_add(cx, first, minus, left.rows(slot, 1))
                cx.release(first)
                first = updated
                updated = _math.emit_scale_add(cx, second, delta, right.rows(slot, 1))
                cx.release(second)
                second = updated
                cx.release(minus)
                cx.release(delta)
            for hits, value in zip(pair, (first, second), strict=True):
                for body, mask in enumerate(hits):
                    cx.issue('copy_if', angular.rows(body, 1), value, mask)
                cx.release(value)
    for pair in masks:
        for hits in pair:
            for mask in hits:
                cx.release(mask)
    for pair in response:
        for tile in pair:
            cx.release(tile)
    for tile in (axes, inverse, active, bound):
        cx.release(tile)
    change = cx.binary('sub', impulse, initial)
    cx.release(initial)
    return impulse, change, velocity


def build(m=None, G=1, *, nbody, slots, iterations=1):
    """Specialize the physical batch, body/slot capacities and fixed sweep count."""
    if nbody < 1 or slots < 0 or iterations < 0:
        raise ValueError('expected positive nbody and nonnegative slots and iterations')
    if m is not None:
        return m.cache((__name__, G, nbody, slots, iterations),
                       lambda: build(G=G, nbody=nbody, slots=slots, iterations=iterations))
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    if not slots:
        shape = cx.shapes[cx.temp(nbody, 6).slot]
        cx.instructions['DMA'] = 2

        @nki.jit
        def empty(cvel):
            tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=cvel)
            nisa.dma_copy(dst=out, src=tile)
            return out

        return _conv.Kernel(*interface, cx.peak, empty, (shape,), input_names=('cvel',), output_names=('cvel',))

    inputs = (cx.temp(nbody, 6), cx.temp(nbody, 9), cx.temp(slots, 2, nl.int32), cx.temp(slots, 9),
              cx.temp(slots, 1), cx.temp(slots, 3), cx.temp(slots, 3), cx.temp(slots, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, inv_inertia, body_id, frame, normal_impulse, friction, old_impulse, valid):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (cvel, inv_inertia, body_id, frame, normal_impulse, friction, old_impulse, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    types = (np.float32, np.float32, np.int32, np.float32, np.float32, np.float32, np.float32, np.int32)
    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)], types)
