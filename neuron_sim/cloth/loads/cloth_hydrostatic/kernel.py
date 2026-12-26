"""Two-sided pressure integration on current, oriented cloth triangles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class ClothHydrostatic(NamedTuple):
    face_force: np.ndarray
    node_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray
    reaction: np.ndarray


BINDING = Binding('cloth_hydrostatic', ('position', 'level_minus', 'level_plus', 'density_minus', 'density_plus',
                                        'gravity', 'fixed'), ClothHydrostatic._fields)


def _rotate(cx, values, turns, direction):
    result = []
    for index in range(3):
        value = cx.select(turns[0], values[(index + direction) % 3], values[index])
        cx.issue('copy_if', value, values[(index - direction) % 3], turns[1])
        result.append(value)
    return result


def _inverse_edge(cx, start, end, crossing):
    delta = cx.binary('sub', start, end)
    inverse = emit_recip_or(cx, delta, crossing, 0.)
    cx.release(delta)
    return inverse


def _side(cx, heights, level, density, magnitude):
    """Rotate a cut face to A wet, C dry. B may lie on either side.

    P, Q, R are the wet endpoints on AB, AC, BC. Integrate APQ and
    BRQ with linear shape functions, then undo the cyclic relabelling.
    """
    op = cx.binary
    depths = [op('sub', level, height) for height in heights]
    dry = [op('lt', depth, 0.) for depth in depths]
    turns = [op('greater', dry[index - 1], dry[index]) for index in (1, 2)]
    _release(cx, *dry)
    first, mid, last = _rotate(cx, depths, turns, 1)
    _release(cx, *depths)
    wet_first = op('ge', first, 0.)
    wet_mid = op('ge', mid, 0.)
    dry_last = op('lt', last, 0.)
    cut = op('mul', wet_first, dry_last)
    one_wet = op('greater', cut, wet_mid)
    two_wet = op('mul', cut, wet_mid)
    _release(cx, wet_first, dry_last)

    along_ab = _inverse_edge(cx, first, mid, one_wet)
    cx.issue('mul', along_ab, along_ab, first)
    cx.issue('add', along_ab, along_ab, wet_mid)
    inverse = _inverse_edge(cx, first, last, cut)
    along_ac = op('mul', first, inverse)
    remaining = op('mul', last, inverse)
    cx.issue('neg', remaining, remaining)
    along_bc = _inverse_edge(cx, mid, last, two_wet)
    cx.issue('mul', along_bc, along_bc, mid)
    _release(cx, inverse, cut, one_wet, two_wet)

    positive_mid = cx.select(wet_mid, mid, 0.)
    cx.release(wet_mid)
    area = op('mul', along_ab, along_ac)
    pair = op('add', first, positive_mid)
    at_first = op('add', pair, first)
    at_p = op('add', pair, positive_mid)
    at_q = op('mul', area, pair)
    cx.issue('mul', at_first, at_first, area)
    cx.issue('mul', at_p, at_p, area)
    at_r = op('mul', remaining, along_bc)
    cx.issue('mul', at_r, at_r, positive_mid)
    cx.issue('add', at_q, at_q, at_r)
    _release(cx, area, pair, positive_mid)

    at_mid = op('mul', at_p, along_ab)
    cx.issue('sub', at_p, at_p, at_mid)
    cx.issue('add', at_first, at_first, at_p)
    cx.issue('mul', remaining, remaining, at_q)
    cx.issue('add', at_first, at_first, remaining)
    at_last = op('mul', at_q, along_ac)
    cx.issue('mul', along_bc, along_bc, at_r)
    cx.issue('add', at_last, at_last, along_bc)
    cx.issue('scale', at_r, at_r, 3.)
    cx.issue('sub', at_r, at_r, along_bc)
    cx.issue('add', at_mid, at_mid, at_r)
    _release(cx, at_p, at_q, at_r, along_ab, along_ac, along_bc, remaining)

    full = op('ge', last, 0.)
    total = op('add', first, mid)
    cx.issue('add', total, total, last)
    factor = op('mul_rows', density, magnitude)
    loads = (at_first, at_mid, at_last)
    for load, depth in zip(loads, (first, mid, last), strict=True):
        cx.issue('add', depth, depth, total)
        cx.issue('copy_if', load, depth, full)
        cx.issue('scale', load, load, 1. / 12.)
        cx.issue('mul', load, load, factor)
    result = _rotate(cx, loads, turns, -1)
    _release(cx, first, mid, last, total, full, factor, *loads, *turns)
    return result


def _sum_rows(cx, values):
    result = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', result, result, values.rows(index, 1))
    return result


def emit(cx, faces, position, level_minus, level_plus, density_minus, density_plus, gravity, fixed):
    """Borrow resident fields and return five owned tiles in binding order."""
    down, magnitude = emit_normalize3(cx, gravity)
    projected = cx.binary('mul_rows', position, down)
    cx.release(down)
    height = cx.binary('add', projected.cols(0), projected.cols(1))
    cx.issue('add', height, height, projected.cols(2))
    cx.issue('neg', height, height)
    cx.release(projected)
    indices = tuple(zip(*faces, strict=True))
    heights = [gather_static(cx, height, column) for column in indices]
    cx.release(height)
    minus = _side(cx, heights, level_minus, density_minus, magnitude)
    plus = _side(cx, heights, level_plus, density_plus, magnitude)
    _release(cx, magnitude, *heights)

    origin, edge1, edge2 = (gather_static(cx, position, column) for column in indices)
    cx.issue('sub', edge1, edge1, origin)
    cx.issue('sub', edge2, edge2, origin)
    area = emit_cross(cx, edge1, edge2)
    cx.issue('scale', area, area, 0.5)
    _release(cx, origin, edge1, edge2)
    corners = []
    for lower, upper in zip(minus, plus, strict=True):
        cx.issue('sub', lower, lower, upper)
        corners.append(_scale(cx, lower, area))
        _release(cx, lower, upper)
    cx.release(area)
    face_force = cx.binary('add', corners[0], corners[1])
    cx.issue('add', face_force, face_force, corners[2])
    node = cx.binary('fill', position, 0.)
    for index, face in enumerate(faces):
        for vertex, force in zip(face, corners, strict=True):
            target = node.rows(vertex, 1)
            cx.issue('add', target, target, force.rows(index, 1))
    _release(cx, *corners)
    moment = emit_cross(cx, position, node)
    torque = _sum_rows(cx, moment)
    cx.release(moment)
    negative = cx.binary('neg', node)
    reaction = cx.binary('fill', node, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fixed)
    cx.release(negative)
    return face_force, node, _sum_rows(cx, node), torque, reaction


def _topology(faces, vertices):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    topology = tuple(map(tuple, faces.tolist()))
    if any(not 0 <= vertex < vertices for face in topology for vertex in face):
        raise IndexError('face vertex out of bounds')
    return topology


def build(m=None, G=1, *, faces, vertices):
    topology = _topology(faces, vertices)
    if not topology:
        raise ValueError('a launch needs at least one face')
    if m is not None:
        return m.cache((__name__, G, topology, vertices), lambda: build(G=G, faces=topology, vertices=vertices))
    cx = Context(G)
    inputs = (cx.temp(vertices, 3), *(cx.temp(len(topology), 1) for _ in range(4)), cx.temp(1, 3), cx.temp(vertices, 1))
    outputs = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, level_minus, level_plus, density_minus, density_plus, gravity, fixed):
        args = (position, level_minus, level_plus, density_minus, density_plus, gravity, fixed)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:7])


def cloth_hydrostatic(position, faces, level_minus, level_plus, density_minus, density_plus,
                      gravity=(0, 0, -9.81), fixed=False, *, G=1):
    """Simulate the float32 batch; only connectivity is static."""
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    if position.dtype != np.float32:
        raise TypeError('expected float32 positions')
    count, vertices = position.shape[:2]
    topology = _topology(faces, vertices)
    fixed = np.broadcast_to(fixed, (count, vertices))
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed flags')
    data = SimpleNamespace(nenv=count, position=position, fixed=fixed,
                           gravity=np.broadcast_to(np.asarray(gravity, np.float32), (count, 3)))
    for name, value in zip(BINDING.reads[1:5], (level_minus, level_plus, density_minus, density_plus), strict=True):
        field = np.broadcast_to(np.asarray(value, np.float32), (count, len(topology)))
        if name.startswith('density') and not all(item >= 0 for item in field.flat):
            raise ValueError('expected nonnegative density')
        setattr(data, name, field)
    result = ClothHydrostatic(*(np.zeros((count, *tail), np.float32) for tail in
                                ((len(topology), 3), (vertices, 3), (3,), (3,), (vertices, 3))))
    if topology and count:
        program = build(G=G, faces=topology, vertices=vertices)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
