"""Runtime-indexed cloth stitches on resident node and seam tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_dot3, emit_scale_add
from neuron_sim.types import Binding


class ClothSeam(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    gap: np.ndarray
    relative_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    energy: np.ndarray


BINDING = Binding('cloth_seam', ('position', 'velocity', 'edges', 'coordinate', 'stiffness', 'damping',
                                 'rest_gap', 'fixed', 'active'), ClothSeam._fields)


def _xyz(cx, scalar):
    result = cx.temp(scalar.shape[0], 3, cx.dtypes[scalar.slot])
    for axis in range(3):
        cx.issue('copy', result.cols(axis), scalar)
    return result


def _weights(cx, coordinate):
    points = coordinate.shape[0]
    first = cx.binary('neg', coordinate)
    cx.issue('offset', first, first, 1.)
    weights = cx.temp(2 * points, 1)
    for point in range(points):
        cx.issue('copy', weights.rows(2 * point, 1), first.rows(point, 1))
        cx.issue('copy', weights.rows(2 * point + 1, 1), coordinate.rows(point, 1))
    cx.release(first)
    result = _xyz(cx, weights)
    cx.release(weights)
    return result


def _gather(cx, edges, position, velocity):
    shape = edges.shape[0], 3
    endpoints = cx.temp(*shape), cx.temp(*shape)
    ones = cx.temp(*shape)
    cx.issue('fill', ones, ones, 1.)
    masks = []
    for node in range(position.shape[0]):
        lower = cx.binary('ge', edges, node)
        upper = cx.binary('le', edges, node)
        cx.issue('mul', lower, lower, upper)
        masks.append(_xyz(cx, lower))
        cx.release(lower)
        cx.release(upper)
        for state, target in zip((position, velocity), endpoints, strict=True):
            if node == 0:
                cx.issue('mul_rows', target, ones, state.rows(node, 1))
            else:
                value = cx.binary('mul_rows', ones, state.rows(node, 1))
                cx.issue('copy_if', target, value, masks[-1])
                cx.release(value)
    cx.release(ones)
    return endpoints, masks


def _interpolate(cx, values, weights):
    seams = values.shape[0] // 4
    cx.issue('mul', values, values, weights)
    points = cx.temp(seams, 6)
    for point in range(2 * seams):
        target = points.rows(point // 2, 1).cols(3 * (point % 2), 3)
        cx.issue('add', target, values.rows(2 * point, 1), values.rows(2 * point + 1, 1))
    cx.release(values)
    return points


def _assemble(cx, pair, weights, masks):
    contributions = cx.temp(*weights.shape)
    for endpoint in range(weights.shape[0]):
        force = pair.rows(endpoint // 4, 1).cols(3 * (endpoint // 2 % 2), 3)
        cx.issue('mul', contributions.rows(endpoint, 1), force, weights.rows(endpoint, 1))
    loads = cx.temp(len(masks), 3)
    for node, mask in enumerate(masks):
        parts = cx.select(mask, contributions, 0.)
        target = loads.rows(node, 1)
        cx.issue('fill', target, target, 0.)
        for endpoint in range(weights.shape[0]):
            cx.issue('add', target, target, parts.rows(endpoint, 1))
        cx.release(parts)
        cx.release(mask)
    cx.release(contributions)
    return loads


def emit(cx, position, velocity, edges, coordinate, stiffness, damping, rest_gap, fixed, active):
    """Borrow inputs; share endpoint ownership and interpolation weights in both directions."""
    endpoints, masks = _gather(cx, edges, position, velocity)
    weights = _weights(cx, coordinate)
    points, speeds = (_interpolate(cx, values, weights) for values in endpoints)
    gap = cx.binary('sub', points.cols(3, 3), points.cols(0, 3))
    cx.issue('sub', gap, gap, rest_gap)
    relative = cx.binary('sub', speeds.cols(3, 3), speeds.cols(0, 3))
    enabled = _xyz(cx, active)
    extension = cx.select(enabled, gap, 0.)
    speed = cx.select(enabled, relative, 0.)
    cx.release(enabled)
    spring = cx.select(active, stiffness, 0.)
    drag = cx.select(active, damping, 0.)
    elastic = _xyz(cx, spring)
    cx.issue('mul', elastic, elastic, extension)
    energy = emit_dot3(cx, elastic, extension)
    cx.issue('scale', energy, energy, 0.5)
    force = emit_scale_add(cx, elastic, drag, speed)
    for tile in (spring, drag, elastic, extension, speed):
        cx.release(tile)
    pair = cx.temp(active.shape[0], 6)
    cx.issue('copy', pair.cols(0, 3), force)
    cx.issue('neg', pair.cols(3, 3), force)
    cx.release(force)
    loads = _assemble(cx, pair, weights, masks)
    cx.release(weights)
    prescribed = _xyz(cx, fixed)
    opposite = cx.binary('neg', loads)
    reaction = cx.select(prescribed, opposite, 0.)
    cx.release(prescribed)
    cx.release(opposite)
    return points, speeds, gap, relative, pair, loads, reaction, energy


def build(m=None, G=1, *, nodes=4, seams=1):
    if m is not None:
        return m.cache((__name__, G, nodes, seams), lambda: build(None, G, nodes=nodes, seams=seams))
    if nodes < 1 or seams < 1:
        raise ValueError('expected nonempty node and seam tiles')
    cx = Context(G)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(4 * seams, 1, nl.int32), cx.temp(2 * seams, 1),
              cx.temp(seams, 1), cx.temp(seams, 1), cx.temp(seams, 3), cx.temp(nodes, 1, nl.int32),
              cx.temp(seams, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, velocity, edges, coordinate, stiffness, damping, rest_gap, fixed, active):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (position, velocity, edges, coordinate, stiffness, damping, rest_gap, fixed, active)
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], types)


def prepare(position, velocity, edges, coordinate, stiffness, damping, rest_gap=0., fixed=False, active=True):
    """Validate and broadcast host inputs without resolving endpoint ownership."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 node states')
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (seam, 2, 2)')
    if (edges < 0).any() or (edges >= position.shape[1]).any():
        raise IndexError('cloth node index out of bounds')
    shape = len(position), len(edges)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    active = np.broadcast_to(active, shape)
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    coordinate = np.broadcast_to(np.asarray(coordinate, np.float32), edges.shape[:2])
    if not ((coordinate >= 0) & (coordinate <= 1)).all():
        raise ValueError('material coordinates must lie in [0, 1]')

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(field[active]).all() or (field[active] < 0).any():
            raise ValueError('expected finite nonnegative active coefficients')
        return field

    return SimpleNamespace(nenv=len(position), position=position, velocity=velocity,
                           edges=np.broadcast_to(edges, shape + (2, 2)),
                           coordinate=np.broadcast_to(coordinate, shape + (2,)),
                           stiffness=coefficient(stiffness), damping=coefficient(damping),
                           rest_gap=np.broadcast_to(np.asarray(rest_gap, np.float32), shape + (3,)),
                           fixed=fixed, active=active)


def cloth_seam(position, velocity, edges, coordinate, stiffness, damping, rest_gap=0., fixed=False, active=True,
               *, G=1):
    data = prepare(position, velocity, edges, coordinate, stiffness, damping, rest_gap, fixed, active)
    shape = data.active.shape
    points, vectors = shape + (2, 3), shape + (3,)
    sizes = points, points, vectors, vectors, points, position.shape, position.shape, shape
    result = ClothSeam(*(np.zeros(size, np.float32) for size in sizes))
    if not data.active.size:
        return result
    program = build(G=G, nodes=position.shape[1], seams=shape[1])
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, raw in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + 128 * G]
            chunk[:] = raw.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
