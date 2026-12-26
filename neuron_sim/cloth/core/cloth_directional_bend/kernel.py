"""Resident directional hinge springs on a static cloth topology."""

from math import pi, tau
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import _shift_if, emit_atan2
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothDirectionalBend(NamedTuple):
    stiffness: np.ndarray
    angle: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_directional_bend', ('reference', 'current', 'warp', 'weft', 'rest_angle', 'active'),
                  ClothDirectionalBend._fields)


def _inverse(cx, length, valid):
    return emit_recip_or(cx, length, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _check_face(cx, valid, length, side, area):
    threshold = _norm(cx, side)
    cx.issue('scale', threshold, threshold, 2.**-23)
    cx.issue('mul', threshold, threshold, length)
    good = cx.binary('greater', area, threshold)
    cx.issue('mul', valid, valid, good)
    _release(cx, good, threshold)


def _material(cx, reference, warp, weft, valid):
    rows = reference.shape[0]
    weights = cx.temp(rows, 2)
    for offset in (0, 6):
        origin = reference.cols(offset, 2)
        edge, side = cx.temp(rows, 3), cx.temp(rows, 3)
        for vector, start in ((edge, offset + 2), (side, offset + 4)):
            cx.issue('sub', vector.cols(0, 2), reference.cols(start, 2), origin)
            cx.issue('fill', vector.cols(2), vector.cols(2), 0.)
        length = _norm(cx, edge)
        det = cx.binary('mul', edge.cols(0), side.cols(1))
        product = cx.binary('mul', edge.cols(1), side.cols(0))
        cx.issue('sub', det, det, product)
        area = cx.binary('abs', det)
        _check_face(cx, valid, length, side, area)
        _release(cx, side, det, product, area)
        inverse = _inverse(cx, length, valid)
        unit = _scale(cx, inverse, edge.cols(0, 2))
        cx.issue('mul', unit, unit, unit)
        if offset == 0:
            cx.issue('copy', weights, unit)
        else:
            cx.issue('add', weights, weights, unit)
        _release(cx, length, inverse, unit, edge)
    cx.issue('scale', weights, weights, 0.5)
    stiffness = cx.binary('mul', warp, weights.cols(1))
    other = cx.binary('mul', weft, weights.cols(0))
    cx.issue('add', stiffness, stiffness, other)
    delta = cx.binary('sub', warp, weft)
    magnitude = cx.binary('abs', delta)
    equal = cx.binary('le', magnitude, 0.)
    cx.issue('copy_if', stiffness, warp, equal)
    _release(cx, weights, other, delta, magnitude, equal)
    return stiffness


def _deviation(cx, angle, rest):
    """Binary remainder with the float32 period, including multi-turn rest angles."""
    difference = cx.binary('sub', angle, rest)
    reduced = cx.binary('abs', difference)
    for exponent in range(125, -1, -1):
        period = tau * 2.**exponent
        _shift_if(cx, reduced, 'ge', period, -period)
    negative = cx.binary('signbit', difference)
    flipped = cx.binary('neg', reduced)
    cx.issue('copy_if', reduced, flipped, negative)
    _release(cx, difference, negative, flipped)
    _shift_if(cx, reduced, 'le', -pi, tau)
    half = cx.binary('fill', reduced, pi)
    above = cx.binary('greater', reduced, half)
    shifted = cx.binary('offset', reduced, -tau)
    cx.issue('copy_if', reduced, shifted, above)
    _release(cx, half, above, shifted)
    return reduced


def _masked_vector(cx, mask, vector):
    for col in range(3):
        value = cx.select(mask, vector.cols(col), 0.)
        cx.issue('copy', vector.cols(col), value)
        cx.release(value)


def emit(cx, hinges, reference, current, warp, weft, rest_angle, active):
    """Borrow six resident inputs and return six tiles in binding order."""
    rows = len(hinges)
    valid = cx.binary('copy', active)
    for row, indices in enumerate(hinges):
        if indices[3] == -1:
            mask = valid.rows(row, 1)
            cx.issue('fill', mask, mask, 0.)
    material = _material(cx, reference, warp, weft, valid)
    start, end, left, right = (gather_static(cx, current, [max(0, row[col]) for row in hinges]) for col in range(4))
    edge = cx.binary('sub', end, start)
    length = _norm(cx, edge)
    cx.issue('sub', left, left, start)
    side = cx.binary('sub', right, end)
    cx.issue('sub', right, right, start)
    _release(cx, start, end)
    normals = emit_cross(cx, edge, left), emit_cross(cx, side, edge)
    areas = [_norm(cx, normal) for normal in normals]
    _check_face(cx, valid, length, left, areas[0])
    _check_face(cx, valid, length, side, areas[1])
    cx.release(side)
    stiffness = cx.select(valid, material, 0.)
    cx.release(material)
    inverse = _inverse(cx, length, valid)
    axis = _scale(cx, inverse, edge)
    cx.release(edge)
    inverses = [_inverse(cx, area, valid) for area in areas]
    first, second = (_scale(cx, inv, normal) for inv, normal in zip(inverses, normals, strict=True))
    _release(cx, *normals, *areas)
    cross = emit_cross(cx, first, second)
    sine = emit_dot3(cx, axis, cross)
    cosine = emit_dot3(cx, first, second)
    raw = emit_atan2(cx, sine, cosine)
    angle = cx.select(valid, raw, 0.)
    _release(cx, cross, sine, cosine, raw)
    _shift_if(cx, angle, 'le', -pi, tau)
    rest = cx.select(valid, rest_angle, 0.)
    error = _deviation(cx, angle, rest)
    cx.release(rest)
    moment = cx.binary('mul', stiffness, error)
    energy = cx.binary('scale', moment, 0.5)
    cx.issue('mul', energy, energy, error)
    cx.issue('mul', moment, moment, length)
    _release(cx, error, length)

    force = cx.temp(rows, 12)
    at_start, at_end = force.cols(0, 3), force.cols(3, 3)
    for col, ray, normal, inv in ((6, left, first, inverses[0]), (9, right, second, inverses[1])):
        fraction = emit_dot3(cx, ray, axis)
        cx.issue('mul', fraction, fraction, inverse)
        cx.issue('mul', inv, inv, moment)
        opposite = _scale(cx, inv, normal)
        _masked_vector(cx, valid, opposite)
        cx.issue('copy', force.cols(col, 3), opposite)
        term = _scale(cx, fraction, opposite)
        if col == 6:
            cx.issue('neg', at_end, term)
        else:
            cx.issue('sub', at_end, at_end, term)
        _release(cx, fraction, opposite, term, ray, normal, inv)
    _release(cx, axis, inverse, moment)
    _masked_vector(cx, valid, at_end)
    cx.issue('add', at_start, force.cols(6, 3), force.cols(9, 3))
    cx.issue('neg', at_start, at_start)
    cx.issue('sub', at_start, at_start, at_end)
    nodes = cx.temp(*current.shape)
    cx.issue('fill', nodes, nodes, 0.)
    for row, indices in enumerate(hinges):
        for slot, vertex in enumerate(indices):
            if vertex >= 0:
                target = nodes.rows(vertex, 1)
                cx.issue('add', target, target, force.rows(row, 1).cols(3 * slot, 3))
    return stiffness, angle, energy, force, nodes, valid


def build(m=None, G=1, *, hinges, vertices):
    """Specialize only the connectivity and sizes, not material or state values."""
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if (hinges[:, :3] < 0).any() or (hinges[:, 3] < -1).any() or (hinges >= vertices).any():
        raise IndexError('hinge vertex out of bounds')
    topology = tuple(map(tuple, hinges.tolist()))
    if m is not None:
        return m.cache((__name__, G, topology, vertices), lambda: build(G=G, hinges=hinges, vertices=vertices))
    cx = Context(G)
    rows = len(topology)
    inputs = [cx.temp(rows, 12), cx.temp(vertices, 3), *(cx.temp(rows, 1) for _ in range(4))]
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, current, warp, weft, rest_angle, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((reference, current, warp, weft, rest_angle, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:6])


def _prepare(reference, current, hinges, warp, weft, rest_angle, active, G):
    if current.ndim != 3 or current.shape[2] != 3 or reference.shape != (len(hinges), 2, 3, 2):
        raise ValueError('expected (E,V,3) positions and (H,2,3,2) material coordinates')
    if current.dtype != np.float32 or reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    shape = len(current), len(hinges)
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    warp, weft, rest = (np.broadcast_to(np.asarray(value, np.float32), shape) for value in (warp, weft, rest_angle))
    if (warp < 0).any() or (weft < 0).any():
        raise ValueError('expected nonnegative bending stiffness')
    program = build(G=G, hinges=hinges, vertices=current.shape[1])
    data = SimpleNamespace(nenv=len(current), reference=np.broadcast_to(reference, (len(current), *reference.shape)),
                           current=current, warp=warp, weft=weft, rest_angle=rest, active=active)
    return program, data


def _run(program, data, launch):
    shape = data.active.shape
    fields = [np.zeros(size, np.float32) for size in (shape, shape, shape, (*shape, 4, 3), data.current.shape, shape)]
    width = 128 * program.G
    if shape[1]:
        for batch, args in enumerate(program.batches(data)):
            for target, result in zip(fields, launch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return ClothDirectionalBend(*fields[:-1], fields[-1].astype(bool))


def cloth_directional_bend(reference, current, hinges, warp, weft, rest_angle=0., active=True, *, G=1):
    """Simulate float32 hinges (a,b,c,d), with d=-1 marking a boundary."""
    program, data = _prepare(reference, current, hinges, warp, weft, rest_angle, active, G)
    return _run(program, data, program.simulate_batch)
