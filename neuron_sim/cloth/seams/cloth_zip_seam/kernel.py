"""Resident zipper with runtime material coordinates and a signed history update."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('cloth_zip_seam',
                  ('position', 'velocity', 'lengths', 'samples', 'bounds', 'progress', 'stiffness', 'damping',
                   'reverse', 'previous_closure', 'fixed', 'rest_gap'),
                  ('front', 'closure', 'change', 'point_position', 'point_velocity', 'gap', 'relative_velocity',
                   'point_force', 'node_force', 'reaction', 'energy', 'edges', 'weights', 'connection',
                   'previous_closure'))
ClothZipSeam = namedtuple('ClothZipSeam', BINDING.writes)


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _fraction(cx, distance, width, ones):
    ratio = emit_div(cx, distance, width, seed=_exact, steps=0)
    partial = cx.binary('greater', width, distance)
    zero = cx.binary('fill', ones, 0.)
    positive = cx.binary('greater', distance, zero)
    clipped = cx.select(partial, ratio, ones)
    result = cx.select(positive, clipped, 0.)
    _release(cx, ratio, partial, positive, clipped, distance, width, zero)
    return result


def _front(cx, bounds, progress, reverse, previous, ones):
    count = ones.shape[0]
    unit = cx.binary('fill', progress, 1.)
    backward = cx.binary('sub', unit, progress)
    front = cx.select(reverse, backward, progress)
    coordinate = cx.binary('mul_rows', ones, front)
    direction = cx.binary('mul_rows', ones, reverse)
    left, right = bounds.rows(0, count), bounds.rows(1, count)
    forward = cx.binary('sub', coordinate, left)
    retreat = cx.binary('sub', right, coordinate)
    covered = cx.select(direction, retreat, forward)
    _release(cx, unit, backward, coordinate, direction, forward, retreat)
    closure = _fraction(cx, covered, cx.binary('sub', right, left), ones)
    zero = cx.binary('fill', ones, 0.)
    active = cx.binary('greater', closure, zero)
    cx.release(zero)
    connection = cx.temp(count, 1, nl.int32)
    cx.issue('fill', connection, connection, -1)
    index = cx.temp(1, 1, nl.int32)
    for row in range(count):
        cx.issue('fill', index, index, row)
        cx.issue('copy_if', connection.rows(row, 1), index, active.rows(row, 1))
    cx.release(index)
    return front, closure, cx.binary('sub', closure, previous), active, connection


def _locate(cx, nodes, arc, sample, edges, weights, ones):
    """Scan knots in material order; an exact interior knot belongs to its left edge."""
    count = sample.shape[0]
    knots = [cx.binary('mul_rows', ones, arc.rows(index, 1)) for index in range(len(nodes))]
    passed = [ones, *(cx.binary('greater', sample, knot) for knot in knots[1:-1]),
              cx.binary('fill', ones, 0.)]
    lower, upper = cx.binary('copy', knots[0]), cx.binary('copy', knots[1])
    index = cx.temp(count, 1, nl.int32)
    for endpoint in range(2):
        cx.issue('fill', edges.cols(endpoint), edges.cols(endpoint), nodes[endpoint])
    for start in range(1, len(nodes) - 1):
        for endpoint, target in enumerate((lower, upper)):
            cx.issue('copy_if', target, knots[start + endpoint], passed[start])
            cx.issue('fill', index, index, nodes[start + endpoint])
            cx.issue('copy_if', edges.cols(endpoint), index, passed[start])
    _release(cx, index, *knots)
    fraction = _fraction(cx, cx.binary('sub', sample, lower), cx.binary('sub', upper, lower), ones)
    cx.issue('sub', weights.cols(0), ones, fraction)
    cx.issue('copy', weights.cols(1), fraction)
    _release(cx, lower, upper, fraction)
    basis = [cx.binary('fill', ones, 0.) for node in nodes]
    for start in range(len(nodes) - 1):
        selected = cx.binary('sub', passed[start], passed[start + 1])
        for endpoint in range(2):
            cx.issue('copy_if', basis[start + endpoint], weights.cols(endpoint), selected)
        cx.release(selected)
    _release(cx, *passed[1:])
    return tuple(zip(nodes, basis, strict=True))


def _interpolate(cx, state, basis, target):
    term = cx.temp(*target.shape)
    cx.issue('fill', target, target, 0.)
    for node, weight in basis:
        for axis in range(3):
            cx.issue('mul_rows', term.cols(axis), weight, state.rows(node, 1).cols(axis))
        cx.issue('add', target, target, term)
    cx.release(term)


def emit(cx, lines, position, velocity, lengths, samples, bounds, progress, stiffness, damping,
         reverse, previous_closure, fixed, rest_gap):
    """Borrow input tiles. Return owned result tiles in binding order, including next history."""
    count = samples.shape[0]
    ones = cx.binary('fill', stiffness, 1.)
    front, closure, change, active, connection = _front(cx, bounds, progress, reverse, previous_closure, ones)
    edges, weights = cx.temp(count, 4, nl.int32), cx.temp(count, 4)
    points, speeds = cx.temp(count, 6), cx.temp(count, 6)
    bases = []
    offset = 0
    for side, nodes in enumerate(lines):
        basis = _locate(cx, nodes, lengths.rows(offset, len(nodes)), samples.cols(side),
                        edges.cols(2 * side, 2), weights.cols(2 * side, 2), ones)
        offset += len(nodes)
        bases.append(basis)
        _interpolate(cx, position, basis, points.cols(3 * side, 3))
        _interpolate(cx, velocity, basis, speeds.cols(3 * side, 3))
    cx.release(ones)
    gap = cx.binary('sub', points.cols(3, 3), points.cols(0, 3))
    cx.issue('sub', gap, gap, rest_gap)
    relative = cx.binary('sub', speeds.cols(3, 3), speeds.cols(0, 3))

    def action(coefficient, vector):
        scale = cx.select(active, coefficient, 0.)
        cx.issue('mul', scale, scale, closure)
        result = _scale(cx, scale, vector)
        cx.release(scale)
        return result

    extension, speed = cx.binary('fill', gap, 0.), cx.binary('fill', relative, 0.)
    for axis in range(3):
        cx.issue('copy_if', extension.cols(axis), gap.cols(axis), active)
        cx.issue('copy_if', speed.cols(axis), relative.cols(axis), active)
    elastic, viscous = action(stiffness, extension), action(damping, speed)
    energy = emit_dot3(cx, elastic, extension)
    _release(cx, extension, speed)
    cx.issue('scale', energy, energy, 0.5)
    pair = cx.temp(count, 6)
    cx.issue('add', pair.cols(0, 3), elastic, viscous)
    cx.issue('neg', pair.cols(3, 3), pair.cols(0, 3))
    _release(cx, elastic, viscous, active)
    loads = cx.binary('fill', position, 0.)
    for side, basis in enumerate(bases):
        for node, weight in basis:
            terms = _scale(cx, weight, pair.cols(3 * side, 3))
            target = loads.rows(node, 1)
            for row in range(count):
                cx.issue('add', target, target, terms.rows(row, 1))
            _release(cx, terms, weight)
    reaction = cx.binary('fill', loads, 0.)
    negative = cx.binary('neg', loads)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fixed)
    cx.release(negative)
    return (front, closure, change, points, speeds, gap, relative, pair, loads, reaction, energy,
            edges, weights, connection, cx.binary('copy', closure))


def build(m=None, G=1, *, lines=((0, 1), (2, 3)), nodes=4, stitches=1):
    if any(np.asarray(line).dtype.kind not in 'iu' or np.ndim(line) != 1 for line in lines):
        raise TypeError('expected integer node vectors')
    lines = tuple(tuple(map(int, line)) for line in lines)
    if len(lines) != 2 or min(map(len, lines)) < 2 or stitches < 1:
        raise ValueError('expected two polylines and at least one stitch')
    if any(not 0 <= node < nodes for line in lines for node in line):
        raise IndexError('invalid polyline node')
    if m is not None:
        return m.cache((__name__, G, lines, nodes, stitches),
                       lambda: build(G=G, lines=lines, nodes=nodes, stitches=stitches))
    cx = Context(G)
    sizes = ((nodes, 3), (nodes, 3), (sum(map(len, lines)), 1), (stitches, 2), (stitches + 1, 1),
             (1, 1), (stitches, 1), (stitches, 1), (1, 1), (stitches, 1), (nodes, 1), (stitches, 3))
    inputs = tuple(cx.temp(*size) for size in sizes)
    indices = tuple(tile.slot for tile in emit(cx, lines, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, velocity, lengths, samples, bounds, progress, stiffness, damping,
               reverse, previous_closure, fixed, rest_gap):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((position, velocity, lengths, samples, bounds, progress, stiffness,
                                      damping, reverse, previous_closure, fixed, rest_gap)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def prepare(position, velocity, lines, lengths, samples, bounds, progress, stiffness, damping,
            *, reverse=False, previous_closure=0., fixed=False, rest_gap=0., G=1):
    """Pack the array interface without resolving any samples or deciding coverage."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 states')
    nenv, nodes = position.shape[:2]
    if np.asarray(reverse).dtype != np.bool_ or np.asarray(fixed).dtype != np.bool_:
        raise TypeError('expected boolean reverse and fixed flags')
    if np.ndim(samples) not in (2, 3) or np.shape(samples)[-1] != 2:
        raise ValueError('expected two material coordinates per stitch')
    stitches = np.shape(samples)[-2]
    program = build(G=G, lines=lines, nodes=nodes, stitches=stitches)
    arcs = [np.broadcast_to(arc, (nenv, len(line))) for arc, line in zip(lengths, lines, strict=True)]
    values = (position, velocity, np.concatenate(arcs, axis=1), samples, bounds, progress, stiffness, damping,
              reverse, previous_closure, fixed, rest_gap)
    data = SimpleNamespace(nenv=nenv)
    for name, value, shape in zip(program.reads, values, program.shapes, strict=True):
        tail = shape[2:] if shape[3] != 1 else shape[2:3]
        if name in ('progress', 'reverse'):
            tail = ()
        setattr(data, name, np.broadcast_to(value, (nenv, *tail)))
    return program, data


def unpack(data, batches):
    count = data.samples.shape[1]
    tails = ((), (count,), (count,), (count, 2, 3), (count, 2, 3), (count, 3), (count, 3),
             (count, 2, 3), data.position.shape[1:], data.position.shape[1:], (count,), (count, 2, 2),
             (count, 2, 2), (count,), (count,))
    return ClothZipSeam(*(np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
                          for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)))


def cloth_zip_seam(*args, **kwargs):
    program, data = prepare(*args, **kwargs)
    return unpack(data, [program.simulate_batch(*batch) for batch in program.batches(data)])
