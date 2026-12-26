"""Fused laminate mechanics on a static triangle incidence graph."""

from math import pi, tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import (
    _join,
    _scale,
    emit_cross,
    emit_dot3,
    emit_mat_mat,
    emit_mat_t,
    emit_mat_vec,
)
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_green
from neuron_sim.types import Binding, make_data_class


class Laminate(NamedTuple):
    membrane: np.ndarray
    coupling: np.ndarray
    bending: np.ndarray
    layer_force: np.ndarray
    layer_moment: np.ndarray
    layer_energy: np.ndarray


class ClothLaminate(NamedTuple):
    strain: np.ndarray
    curvature: np.ndarray
    response: Laminate
    energy: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


class Mesh(NamedTuple):
    vertices: int
    faces: tuple
    layers: int


BINDING = Binding('cloth_laminate', ('reference', 'current', 'material', 'active', 'fixed'),
                  ('strain', 'curvature', *Laminate._fields, 'force', 'moment', 'energy', 'node_force',
                   'reaction', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _hinges(faces):
    owners = {}
    for index, face in enumerate(faces):
        if len(set(face)) < 3:
            continue
        for corner in range(3):
            start, end, tip = face[corner:] + face[:corner]
            key = min(start, end), max(start, end)
            if key not in owners:
                owners[key] = index, start, tip
            else:
                other, origin, opposite = owners[key]
                if origin != end:
                    raise ValueError('expected consistently oriented manifold edges')
                yield end, start, opposite, tip, other, index
                owners[key] = None, None, None


def _zeros(cx, rows, width):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _valid(cx, area, length, side):
    threshold = cx.binary('scale', length, 2.**-23)
    return cx.binary('greater', area, cx.binary('mul', threshold, _norm(cx, side)))


def _surface(cx, faces, reference, current):
    def edges(points):
        origin, end, tip = (gather_static(cx, points, ids) for ids in faces)
        return cx.binary('sub', end, origin), cx.binary('sub', tip, origin)

    along, across = edges(reference)
    length = _norm(cx, along)
    double = _norm(cx, emit_cross(cx, along, across))
    valid = _valid(cx, double, length, across)
    area = cx.select(valid, cx.binary('scale', double, .5), 0.)
    inv = emit_recip_or(cx, length, valid, 0.)
    first = _scale(cx, inv, along)
    projection = emit_dot3(cx, first, across)
    rise = emit_recip_or(cx, cx.binary('mul', double, inv), valid, 0.)

    def transverse(base, side):
        return _scale(cx, rise, cx.binary('sub', side, _scale(cx, projection, base)))

    basis = first, transverse(first, across)
    along, across = edges(current)
    tangent = _scale(cx, inv, along)
    lateral = transverse(tangent, across)
    gradient = _join(cx, *(part.cols(axis) for axis in range(3) for part in (tangent, lateral)))
    green = emit_green(cx, gradient, valid)
    strain = _join(cx, green.cols(0), green.cols(3), cx.binary('scale', green.cols(1), 2.))
    slope = cx.binary('neg', cx.binary('mul', cx.binary('mul', inv, projection), rise))
    return strain, valid, area, basis, (tangent, lateral, inv, slope, rise)


def _principal(cx, angle):
    low = cx.binary('le', angle, -pi)
    high = cx.binary('lt', cx.binary('neg', angle), -pi)
    wrapped = cx.select(low, cx.binary('offset', angle, tau), angle)
    return cx.select(high, cx.binary('offset', angle, -tau), wrapped)


def _fold(cx, ids, reference, current, valid, area, basis, curvature):
    count = len(ids[0])

    def both(indices):
        points = cx.temp(2 * count, 3)
        for index, source in enumerate((reference, current)):
            cx.issue('copy', points.rows(index * count, count), gather_static(cx, source, indices))
        return points

    start, end, left, right = map(both, ids[:4])
    edge = cx.binary('sub', end, start)
    length = _norm(cx, edge)
    sides = cx.binary('sub', left, start), cx.binary('sub', right, end)
    normals = emit_cross(cx, edge, sides[0]), emit_cross(cx, sides[1], edge)
    sizes = [_norm(cx, normal) for normal in normals]
    good = cx.binary('mul', *(_valid(cx, size, length, side) for size, side in zip(sizes, sides, strict=True)))
    axis = _scale(cx, emit_recip_or(cx, length, good, 0.), edge)
    inverses = [emit_recip_or(cx, size, good, 0.) for size in sizes]
    units = [_scale(cx, inv, normal) for inv, normal in zip(inverses, normals, strict=True)]
    sine = emit_dot3(cx, axis, emit_cross(cx, *units))
    cosine = cx.select(good, emit_dot3(cx, *units), 1.)
    angle = _principal(cx, emit_atan2(cx, sine, cosine))

    def moved(tile):
        return tile.rows(count, count)

    enabled = cx.binary('mul', good.rows(0, count), moved(good))
    for indices in ids[4:]:
        cx.issue('mul', enabled, enabled, gather_static(cx, valid, indices))
    change = _principal(cx, cx.binary('sub', moved(angle), angle.rows(0, count)))
    modes = []
    for indices in ids[4:]:
        first, second = (emit_dot3(cx, axis.rows(0, count), gather_static(cx, part, indices)) for part in basis)
        dyad = _join(cx, cx.binary('mul', second), cx.binary('mul', first),
                     cx.binary('scale', cx.binary('mul', first, second), -2.))
        double = cx.binary('scale', gather_static(cx, area, indices), 2.)
        weight = cx.binary('mul', length.rows(0, count), emit_recip_or(cx, double, enabled, 0.))
        modes.append(_scale(cx, weight, dyad))
        scatter_add_static(cx, curvature, indices, _scale(cx, change, modes[-1]))

    tips, contributions = [], []
    reciprocal = emit_recip_or(cx, moved(length), enabled, 0.)
    for index, side in enumerate(sides):
        factor = cx.binary('mul', moved(length), moved(inverses[index]))
        tip = _scale(cx, cx.binary('neg', factor), moved(units[index]))
        fraction = cx.binary('mul', emit_dot3(cx, moved(side), moved(axis)), reciprocal)
        if index:
            cx.issue('offset', fraction, fraction, 1.)
        tips.append(tip)
        contributions.append(_scale(cx, fraction, tip))
    grad_end = cx.binary('neg', cx.binary('add', *contributions))
    grad_start = cx.binary('sub', cx.binary('neg', cx.binary('add', *tips)), grad_end)
    return modes, (grad_start, grad_end, *tips)


def _layers(cx, material, active, strain, curvature, layers):
    depth, centre, angle, warp, weft, shear = (cx.select(active, material.cols(col), 0.) for col in range(6))
    sine, cosine = emit_sincos(cx, angle)
    along, across, mixed = cx.binary('mul', cosine), cx.binary('mul', sine), cx.binary('mul', cosine, sine)
    rotation = _join(cx, along, across, mixed, across, along, cx.binary('neg', mixed),
                     cx.binary('scale', mixed, -2.), cx.binary('scale', mixed, 2.), cx.binary('sub', along, across))
    weighted = _join(cx, *(_scale(cx, cx.binary('mul', depth, modulus), rotation.cols(3 * index, 3))
                           for index, modulus in enumerate((warp, weft, shear))))
    membrane = emit_mat_mat(cx, emit_mat_t(cx, rotation), weighted)
    coupling = _scale(cx, centre, membrane)
    inertia = cx.binary('add', cx.binary('mul', centre), cx.binary('scale', cx.binary('mul', depth), 1. / 12))
    bending = _scale(cx, inertia, membrane)
    rows = strain.shape[0]
    indices = tuple(index // layers for index in range(rows * layers))
    mid, bend = (gather_static(cx, value, indices) for value in (strain, curvature))
    force = cx.binary('add', emit_mat_vec(cx, membrane, mid), emit_mat_vec(cx, coupling, bend))
    moment = cx.binary('add', emit_mat_vec(cx, coupling, mid), emit_mat_vec(cx, bending, bend))
    work = cx.binary('add', cx.binary('mul', force, mid), cx.binary('mul', moment, bend))
    energy = cx.temp(rows * layers, 1)
    cx.issue('sum_cols', energy, work)
    cx.issue('scale', energy, energy, .5)

    def total(value):
        result = _zeros(cx, rows, value.shape[1])
        scatter_add_static(cx, result, indices, value)
        return result

    response = total(membrane), total(coupling), total(bending), force, moment, energy
    return response, total(force), total(moment), total(energy)


def emit(cx, mesh, reference, current, material, active, fixed):
    """Emit all face, interior-edge, layer and vertex operations in one context."""
    faces = tuple(zip(*mesh.faces, strict=True))
    hinges = tuple(zip(*_hinges(mesh.faces), strict=True))
    strain, valid, area, basis, mapping = _surface(cx, faces, reference, current)
    curvature = _zeros(cx, len(mesh.faces), 3)
    if hinges:
        modes, derivatives = _fold(cx, hinges, reference, current, valid, area, basis, curvature)
    response, force, moment, density = _layers(cx, material, active, strain, curvature, mesh.layers)
    energy = cx.binary('mul', area, density)
    stress = _scale(cx, area, force)
    tangent, lateral, inv, slope, rise = mapping

    def traction(first, second):
        return cx.binary('add', _scale(cx, stress.cols(first), tangent), _scale(cx, stress.cols(second), lateral))

    transverse = traction(2, 1)
    end = cx.binary('add', _scale(cx, inv, traction(0, 2)), _scale(cx, slope, transverse))
    tip = _scale(cx, rise, transverse)
    loads = cx.binary('add', end, tip), cx.binary('neg', end), cx.binary('neg', tip)
    node = _zeros(cx, mesh.vertices, 3)
    for indices, load in zip(faces, loads, strict=True):
        scatter_add_static(cx, node, indices, load)
    if hinges:
        integrated = _scale(cx, area, moment)
        torque = cx.binary('add', *(emit_dot3(cx, gather_static(cx, integrated, indices), mode)
                                    for indices, mode in zip(hinges[4:], modes, strict=True)))
        negative = cx.binary('neg', torque)
        for indices, derivative in zip(hinges[:4], derivatives, strict=True):
            scatter_add_static(cx, node, indices, _scale(cx, negative, derivative))
    reaction = _zeros(cx, mesh.vertices, 3)
    opposite = cx.binary('neg', node)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
    return strain, curvature, *response, force, moment, energy, node, reaction, valid


def build(m, G=1):
    cx = Context(G)
    rows = len(m.faces) * m.layers
    inputs = (cx.temp(m.vertices, 3), cx.temp(m.vertices, 3), cx.temp(rows, 6),
              cx.temp(rows, 1, nl.int32), cx.temp(m.vertices, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, m, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, current, material, active, fixed):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((reference, current, material, active, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            target = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            outputs.append(target)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], (np.float32,) * 3 + (np.int32,) * 2)


def bind(reference, current, faces, thickness, offset, angle, warp, weft, shear, active=True, fixed=False):
    if current.ndim != 3 or current.shape[-1] != 3 or reference.shape != current.shape[1:]:
        raise ValueError('expected reference (V,3) and current (E,V,3)')
    if current.dtype != np.float32 or reference.dtype != np.float32:
        raise TypeError('expected float32 geometry')
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (F,3)')
    if any(not 0 <= vertex < len(reference) for vertex in faces.flat):
        raise IndexError('face vertex out of bounds')
    if np.asarray(active).dtype != np.bool_ or np.asarray(fixed).dtype != np.bool_:
        raise TypeError('expected boolean masks')
    values = [np.asarray(value, np.float32) for value in (thickness, offset, angle, warp, weft, shear)]
    base = len(current), len(faces)
    widths = {value.shape[-1] for value in (*values, np.asarray(active)) if value.ndim and value.shape[-1] != 1}
    if len(widths) > 1 or 0 in widths:
        raise ValueError('expected matching nonempty layers')
    shape = (*base, next(iter(widths), 1))
    active = np.broadcast_to(active, shape)
    material = np.stack([np.broadcast_to(value, shape) for value in values], axis=-1)
    if any((material[..., col][active] < 0).any() for col in (0, 3, 4, 5)):
        raise ValueError('expected nonnegative thickness and moduli')
    mesh = Mesh(len(reference), tuple(map(tuple, faces.tolist())), shape[-1])
    outputs = [(*base, 3)] * 2 + [(*base, 3, 3)] * 3 + [(*shape, 3)] * 2 + [shape] + [(*base, 3)] * 2
    outputs += [base, current.shape, current.shape]
    return mesh, _Data(len(current), np.float32, np.broadcast_to(reference, current.shape), current, material,
                       active, np.broadcast_to(fixed, current.shape[:2]),
                       *(np.empty(size, np.float32) for size in outputs), np.empty(base, bool))


def cloth_laminate(reference, current, faces, thickness, offset, angle, warp, weft, shear, active=True, fixed=False,
                   *, G=1):
    mesh, data = bind(reference, current, faces, thickness, offset, angle, warp, weft, shear, active, fixed)
    result = build(mesh, G).simulate(data)
    response = Laminate(*(getattr(result, name) for name in Laminate._fields))
    return ClothLaminate(result.strain, result.curvature, response, result.energy, result.node_force,
                         result.reaction, result.valid)
