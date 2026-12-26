"""Resident signed dihedral springs with static vertex connectivity."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class HingeBending(NamedTuple):
    angle: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_hinge_bending', ('position', 'rest_angle', 'stiffness', 'active'), HingeBending._fields)
PI = float(np.float32(np.pi))


def _principal(cx, delta):
    """Binary long division by float32 tau, including multi-turn rest angles."""
    magnitude = cx.binary('abs', delta)
    finite = cx.binary('lt', magnitude, float('inf'))
    negative = cx.binary('signbit', delta)
    for exponent in range(125, -1, -1):
        divisor = 2 * PI * 2**exponent
        take = cx.binary('ge', magnitude, divisor)
        reduced = cx.binary('offset', magnitude, -divisor)
        cx.issue('copy_if', magnitude, reduced, take)
        _release(cx, reduced, take)
    reverse = cx.binary('neg', magnitude)
    cx.issue('copy_if', magnitude, reverse, negative)
    _release(cx, reverse, negative)
    low = cx.binary('le', magnitude, -PI)
    half = cx.binary('fill', magnitude, PI)
    high = cx.binary('greater', magnitude, half)
    cx.release(half)
    for mask, offset in ((low, 2 * PI), (high, -2 * PI)):
        shifted = cx.binary('offset', magnitude, offset)
        cx.issue('copy_if', magnitude, shifted, mask)
        _release(cx, shifted, mask)
    result = cx.select(finite, magnitude, float('nan'))
    _release(cx, magnitude, finite)
    return result


def _face(cx, edge, side, length):
    normal = emit_cross(cx, edge, side)
    area = _norm(cx, normal)
    extent = _norm(cx, side)
    threshold = cx.binary('scale', length, 2.**-23)
    cx.issue('mul', threshold, threshold, extent)
    good = cx.binary('greater', area, threshold)
    _release(cx, threshold, extent)
    return normal, area, good


def _unit(cx, vector, length, valid):
    inverse = emit_recip_or(cx, length, valid, 0.)
    unit = _scale(cx, inverse, vector)
    return unit, inverse


def emit(cx, position, rest_angle, stiffness, active, hinges):
    """Borrow input tiles and return angle, energy, row forces, assembled forces and validity."""
    points = []
    for column in zip(*hinges, strict=True):
        source = gather_static(cx, position, column)
        point = cx.temp(len(hinges), 3)
        cx.issue('fill', point, point, 0.)
        for component in range(3):
            cx.issue('copy_if', point.cols(component), source.cols(component), active)
        cx.release(source)
        points.append(point)
    start, end, left, right = points
    edge = cx.binary('sub', end, start)
    length = _norm(cx, edge)
    inward = cx.binary('sub', left, start)
    outward = cx.binary('sub', end, right)
    across = cx.binary('sub', right, start)
    _release(cx, *points)
    first, area1, valid = _face(cx, edge, inward, length)
    second, area2, good = _face(cx, edge, outward, length)
    cx.issue('mul', valid, valid, good)
    _release(cx, outward, good)
    axis, inv_length = _unit(cx, edge, length, valid)
    normal1, inv1 = _unit(cx, first, area1, valid)
    normal2, inv2 = _unit(cx, second, area2, valid)
    _release(cx, edge, first, second, area1, area2)
    cross = emit_cross(cx, normal1, normal2)
    sine = emit_dot3(cx, axis, cross)
    cosine = emit_dot3(cx, normal1, normal2)
    cx.release(cross)
    raw = emit_atan2(cx, sine, cosine)
    angle = cx.select(valid, raw, 0.)
    _release(cx, raw, sine, cosine)
    tie = cx.binary('le', angle, -PI)
    positive = cx.binary('fill', angle, PI)
    cx.issue('copy_if', angle, positive, tie)
    _release(cx, tie, positive)
    delta = cx.select(valid, rest_angle, 0.)
    cx.issue('sub', delta, angle, delta)
    error = _principal(cx, delta)
    cx.release(delta)
    moment = cx.select(valid, stiffness, 0.)
    cx.issue('mul', moment, moment, error)
    energy = cx.binary('scale', moment, 0.5)
    cx.issue('mul', energy, energy, error)
    safe_length = cx.select(valid, length, 1.)
    cx.issue('mul', moment, moment, safe_length)
    _release(cx, error, length, safe_length)

    force = cx.temp(len(hinges), 12)
    at_start, at_end, at_left, at_right = (force.cols(offset, 3) for offset in range(0, 12, 3))
    cx.issue('fill', at_end, at_end, 0.)
    for side, normal, inverse, target in ((inward, normal1, inv1, at_left), (across, normal2, inv2, at_right)):
        cx.issue('mul', inverse, moment, inverse)
        fraction = emit_dot3(cx, side, axis)
        cx.issue('mul', fraction, fraction, inv_length)
        opposite = _scale(cx, inverse, normal)
        cx.issue('fill', target, target, 0.)
        for component in range(3):
            cx.issue('copy_if', target.cols(component), opposite.cols(component), valid)
        contribution = _scale(cx, fraction, opposite)
        cx.issue('sub', at_end, at_end, contribution)
        _release(cx, fraction, opposite, contribution, side, normal, inverse)
    _release(cx, axis, inv_length, moment)
    zero = cx.binary('fill', valid, 0.)
    invalid = cx.binary('le', valid, 0.)
    for component in range(3):
        cx.issue('copy_if', at_end.cols(component), zero, invalid)
    _release(cx, zero, invalid)
    cx.issue('add', at_start, at_left, at_right)
    cx.issue('neg', at_start, at_start)
    cx.issue('sub', at_start, at_start, at_end)
    nodes = cx.temp(*position.shape)
    cx.issue('fill', nodes, nodes, 0.)
    for row, vertices in enumerate(hinges):
        for local, vertex in enumerate(vertices):
            target = nodes.rows(int(vertex), 1)
            cx.issue('add', target, target, force.rows(row, 1).cols(3 * local, 3))
    return angle, energy, force, nodes, valid


def build(m=None, G=1, *, vertices, hinges):
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu' or not len(hinges):
        raise ValueError('expected nonempty integer hinges (hinge, 4)')
    topology = tuple(map(tuple, hinges.tolist()))
    if any(not 0 <= vertex < vertices for row in topology for vertex in row):
        raise IndexError('hinge vertex out of bounds')
    if m is not None:
        return m.cache((__name__, G, vertices, topology), lambda: build(G=G, vertices=vertices, hinges=topology))
    cx = Context(G)
    inputs = [cx.temp(vertices, 3), *(cx.temp(len(topology), 1) for _ in range(3))]
    indices = tuple(tile.slot for tile in emit(cx, *inputs, topology))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, rest_angle, stiffness, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((position, rest_angle, stiffness, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:4])


def cloth_hinge_bending(position, hinges, rest_angle=0., stiffness=1., active=True, *, G=1):
    """Simulate float32 (environment, vertex, xyz) cloth with static (hinge, 4) indices."""
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if position.dtype != np.float32:
        raise TypeError('expected float32 positions')
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    shape = (len(position), len(hinges))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    data = SimpleNamespace(nenv=len(position), position=position, active=active,
                           rest_angle=np.broadcast_to(rest_angle, shape), stiffness=np.broadcast_to(stiffness, shape))
    result = HingeBending(np.empty(shape, np.float32), np.empty(shape, np.float32),
                          np.empty((*shape, 4, 3), np.float32), np.zeros_like(position), np.empty(shape, bool))
    if len(hinges):
        program = build(G=G, vertices=position.shape[1], hinges=hinges)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
