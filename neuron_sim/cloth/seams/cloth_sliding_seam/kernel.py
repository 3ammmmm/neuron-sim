"""Sliding stitches on two independently sampled material edges."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('cloth_sliding_seam',
                  ('position', 'velocity', 'coordinate', 'limits', 'stiffness', 'tangent_stiffness',
                   'friction', 'damping', 'slip', 'active', 'fixed'),
                  ('point_position', 'point_velocity', 'tangent', 'slip', 'travel', 'sticking',
                   'sliding', 'limited', 'point_force', 'node_force', 'reaction'))
ClothSlidingSeam = namedtuple('ClothSlidingSeam', BINDING.writes)


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, edges, knots):
    """Vectorize over stitches; only topology and material knots are static."""
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    base, neutral = (fields['coordinate'].cols(side) for side in range(2))
    lower, upper = (fields['limits'].cols(side) for side in range(2))
    anchor, rail = edges
    left, right = knots
    rows = base.shape[0]
    op = cx.binary
    one = op('fill', base, 1.)
    zero = op('fill', base, 0.)

    def pair(first, second):
        width = first.shape[1]
        result = cx.temp(rows, 2 * width)
        cx.issue('copy', result.cols(0, width), first)
        cx.issue('copy', result.cols(width, width), second)
        return result

    def clip(value, low, high):
        bounded = cx.select(op('greater', low, value), low, value)
        return cx.select(op('greater', bounded, high), high, bounded)

    def locate(grid, value):
        index = op('fill', value, 0.)
        start = op('fill', value, grid[0])
        inverse = op('fill', value, 1. / (grid[1] - grid[0]))
        for segment in range(1, len(grid) - 1):
            passed = op('ge', value, grid[segment])
            cx.issue('add', index, index, passed)
            for dest, number in ((start, grid[segment]), (inverse, 1. / (grid[segment + 1] - grid[segment]))):
                constant = op('fill', value, number)
                cx.issue('copy_if', dest, constant, passed)
                cx.release(constant)
            cx.release(passed)
        fraction = op('mul', op('sub', value, start), inverse)
        return index, fraction

    def weights(nodes, index, fraction):
        complement = op('sub', one, fraction)
        previous = before = zero
        result = []
        for segment in range(len(nodes) - 1):
            mask = op('lt', index, segment + 1)
            selected = op('sub', mask, before)
            result.append(op('add', previous, op('mul', selected, complement)))
            previous = op('mul', selected, fraction)
            before = mask
        return (*result, previous)

    def interpolate(state, nodes, factors):
        result = cx.temp(rows, 3)
        cx.issue('fill', result, result, 0.)
        for node, factor in zip(nodes, factors, strict=True):
            for axis in range(3):
                part = op('mul_rows', factor, state.rows(node, 1).cols(axis))
                column = result.cols(axis)
                cx.issue('add', column, column, part)
                cx.release(part)
        return result

    delta = op('sub', gather_static(cx, position, rail[1:]), gather_static(cx, position, rail[:-1]))
    squared = emit_dot3(cx, delta, delta)
    safe = cx.select(op('le', squared, 0.), op('fill', squared, 1.), squared)
    inverse_length = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    lengths = op('mul', squared, inverse_length)
    arc = [zero]
    spans = []
    for segment in range(len(rail) - 1):
        spans.append(op('mul_rows', one, lengths.rows(segment, 1)))
        arc.append(op('add', arc[-1], spans[-1]))

    def distance(index, fraction):
        start, span = op('copy', zero), op('copy', spans[0])
        for segment in range(1, len(spans)):
            mask = op('ge', index, segment)
            cx.issue('copy_if', start, arc[segment], mask)
            cx.issue('copy_if', span, spans[segment], mask)
            cx.release(mask)
        return op('add', start, op('mul', fraction, span))

    def frame(distance, recover=False):
        direction = cx.temp(rows, 3)
        cx.issue('fill', direction, direction, 0.)
        span = op('copy', one)
        if recover:
            start = op('copy', zero)
            knot, width = op('fill', zero, right[0]), op('fill', zero, right[1] - right[0])
        for segment, length in enumerate(spans):
            reached = op('sub', one, op('greater', arc[segment], distance))
            mask = op('mul', reached, op('greater', length, zero))
            cx.issue('copy_if', span, length, mask)
            for axis in range(3):
                component = op('mul_rows', one, delta.rows(segment, 1).cols(axis))
                cx.issue('copy_if', direction.cols(axis), component, mask)
                cx.release(component)
            if recover:
                cx.issue('copy_if', start, arc[segment], mask)
                for dest, number in ((knot, right[segment]), (width, right[segment + 1] - right[segment])):
                    constant = op('fill', zero, number)
                    cx.issue('copy_if', dest, constant, mask)
                    cx.release(constant)
        inverse = emit_recip(cx, span, seed=_exact, steps=0)
        tangent = _scale(cx, inverse, direction)
        if not recover:
            return tangent
        fraction = op('mul', op('sub', distance, start), inverse)
        return tangent, op('sub', op('add', knot, op('mul', fraction, width)), neutral)

    old = cx.select(fields['active'], fields['slip'], 0.)
    support = locate(left, base)
    previous = locate(right, op('add', neutral, old))
    anchor_weights = weights(anchor, *support)
    start = interpolate(position, anchor, anchor_weights)
    prior = interpolate(position, rail, weights(rail, *previous))
    origin = distance(*previous)
    stiffness, friction = fields['tangent_stiffness'], fields['friction']
    trial = op('mul', stiffness, emit_dot3(cx, op('sub', start, prior), frame(origin)))
    valid = cx.select(fields['active'], op('greater', arc[-1], zero), 0.)
    moving = op('mul', valid, op('greater', op('abs', trial), friction))
    positive = op('greater', trial, zero)
    signed = cx.select(positive, friction, op('neg', friction))
    denominator = cx.select(op('greater', stiffness, zero), stiffness, 1.)
    request = emit_div(cx, op('sub', trial, signed), denominator, seed=_exact, steps=0)
    low, high = (distance(*locate(right, op('add', neutral, bound))) for bound in (lower, upper))
    target = clip(op('add', origin, cx.select(moving, request, 0.)), low, high)
    interior = cx.select(positive, op('greater', high, target), op('greater', target, low))
    sliding = op('mul', moving, interior)
    limited = op('sub', moving, sliding)
    tangent, offset = frame(target, recover=True)
    offset = cx.select(limited, cx.select(positive, upper, lower), clip(offset, lower, upper))
    updated = cx.select(moving, offset, old)
    travel = op('sub', target, origin)
    slider = locate(right, op('add', neutral, updated))
    rail_weights = weights(rail, *slider)
    end = interpolate(position, rail, rail_weights)
    speed = interpolate(velocity, anchor, anchor_weights)
    other = interpolate(velocity, rail, rail_weights)
    link = op('add', _scale(cx, fields['stiffness'], op('sub', end, start)),
              _scale(cx, fields['damping'], op('sub', other, speed)))
    axial = cx.select(limited, op('sub', trial, op('mul', stiffness, travel)), cx.select(moving, signed, trial))
    force = op('sub', link, _scale(cx, op('add', emit_dot3(cx, link, tangent), axial), tangent))
    invalid = op('le', valid, 0.)
    for axis in range(3):
        cx.issue('copy_if', force.cols(axis), zero, invalid)
    opposite = op('neg', force)
    loads = op('fill', position, 0.)
    for nodes, factors, load in ((anchor, anchor_weights, force), (rail, rail_weights, opposite)):
        contributions = [_scale(cx, factor, load) for factor in factors]
        for stitch in range(rows):
            for node, contribution in zip(nodes, contributions, strict=True):
                dest = loads.rows(node, 1)
                cx.issue('add', dest, dest, contribution.rows(stitch, 1))
    reaction = op('fill', loads, 0.)
    negative = op('neg', loads)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fields['fixed'])

    def integer(value):
        result = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', result, value)
        return result

    return (pair(start, end), pair(speed, other), tangent, updated, travel, integer(op('sub', valid, moving)),
            integer(sliding), integer(limited), pair(force, opposite), loads, reaction,
            integer(pair(support[0], slider[0])), pair(support[1], slider[1]))


def build(m=None, G=1, *, nodes, stitches, edges, knots):
    if any(np.asarray(side).dtype.kind not in 'iu' or np.ndim(side) != 1 for side in edges):
        raise ValueError('expected integer node lists')
    edges = tuple(tuple(map(int, side)) for side in edges)
    knots = tuple(tuple(map(float, np.asarray(side, np.float32))) for side in knots)
    if m is not None:
        return m.cache((__name__, G, nodes, stitches, edges, knots),
                       lambda: build(G=G, nodes=nodes, stitches=stitches, edges=edges, knots=knots))
    for sequence, grid in zip(edges, knots, strict=True):
        if len(sequence) < 2 or len(sequence) != len(grid) or not all(np.isfinite(grid)):
            raise ValueError('expected matching finite edge and grid')
        if any(first >= second for first, second in zip(grid[:-1], grid[1:], strict=True)):
            raise ValueError('expected increasing knots')
        if min(sequence) < 0 or max(sequence) >= nodes:
            raise IndexError('cloth node index out of bounds')
    cx = Context(G)
    for name in BINDING.reads:
        count = nodes if name in ('position', 'velocity', 'fixed') else stitches
        width = 3 if name in ('position', 'velocity') else 2 if name in ('coordinate', 'limits') else 1
        cx.fields[name] = cx.temp(count, width, nl.int32 if name in ('active', 'fixed') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, edges, knots))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, coordinate, limits, stiffness, tangent_stiffness, friction, damping, slip,
               active, fixed):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, coordinate, limits, stiffness, tangent_stiffness,
                                       friction, damping, slip, active, fixed)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(BINDING.reads)], (np.float32,) * 9 + (np.int32,) * 2,
                  output_names=(*BINDING.writes, 'segment', 'fraction'))


def cloth_sliding_seam(position, velocity, edges, knots, coordinate, limits, stiffness, tangent_stiffness,
                       friction, damping=0., slip=0., active=True, fixed=False, *, G=1, diagnostics=False):
    """Simulate the reference contract; diagnostics also returns final segment indices and fractions."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 node states')
    coordinate = np.asarray(coordinate, np.float32)
    if coordinate.ndim != 2 or coordinate.shape[1] != 2 or not np.isfinite(coordinate).all():
        raise ValueError('expected coordinates (stitch, 2)')
    shape = len(position), len(coordinate)
    data = SimpleNamespace(nenv=len(position), position=position, velocity=velocity,
                           coordinate=np.broadcast_to(coordinate, shape + (2,)),
                           limits=np.broadcast_to(limits, shape + (2,)),
                           fixed=np.broadcast_to(fixed, position.shape[:2]))
    for name, value in zip(BINDING.reads[4:-1], (stiffness, tangent_stiffness, friction, damping, slip, active),
                           strict=True):
        setattr(data, name, np.broadcast_to(value, shape))
    if data.active.dtype != np.bool_ or data.fixed.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    tails = ((2, 3), (2, 3), (3,), (), (), (), (), (), (2, 3))
    sizes = [shape + tail for tail in tails] + [position.shape] * 2 + [shape + (2,)] * 2
    arrays = [np.empty(size, np.bool_ if 5 <= index <= 7 else np.int32 if index == 11 else np.float32)
              for index, size in enumerate(sizes)]
    if len(coordinate):
        program = build(G=G, nodes=position.shape[1], stitches=len(coordinate), edges=edges, knots=knots)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for dest, physical in zip(arrays, program.simulate_batch(*args), strict=True):
                chunk = dest[start:start + 128 * G]
                chunk[:] = physical.reshape(128 * G, *dest.shape[1:])[:len(chunk)]
    else:
        arrays[9].fill(0)
        arrays[10].fill(0)
    result = ClothSlidingSeam(*arrays[:11])
    return (result, *arrays[11:]) if diagnostics else result
