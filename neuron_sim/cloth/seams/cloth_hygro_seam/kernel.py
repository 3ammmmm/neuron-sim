"""Resident swelling triangles and directed shared-edge springs."""

from math import isfinite
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release, _scale
from neuron_sim.cloth.seams.cloth_seam_rotation.kernel import _align, _geometry, _gradient
from neuron_sim.cloth.thermal.cloth_thermal_bend.kernel import _inverse, _principal, _target
from neuron_sim.cloth.thermal.cloth_thermal_metric.kernel import _baseline, _combine, _elastic, _topology
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.seams.cloth_hygro_seam.static import BINDING, edge_frames


class ClothHygroSeam(NamedTuple):
    reference_metric: np.ndarray
    membrane_energy: np.ndarray
    face_force: np.ndarray
    face_valid: np.ndarray
    natural_angle: np.ndarray
    angle: np.ndarray
    bending_energy: np.ndarray
    moment: np.ndarray
    seam_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def _require(cx, valid, condition):
    cx.issue('mul', valid, valid, condition)
    cx.release(condition)


def _finite(cx, valid, *tiles):
    for tile in tiles:
        magnitude = cx.binary('abs', tile)
        finite = cx.binary('lt', magnitude, float('inf'))
        for col in range(tile.shape[1]):
            cx.issue('mul', valid, valid, finite.cols(col))
        _release(cx, magnitude, finite)


def _masked(cx, valid, tile):
    result = cx.binary('fill', tile, 0.)
    for col in range(tile.shape[1]):
        cx.issue('copy_if', result.cols(col), tile.cols(col), valid)
    return result


def _swelling(cx, edges, valid, water, material):
    moisture = cx.select(valid, water, 0.)
    alpha = _masked(cx, valid, material.cols(0, 2))
    stretch = cx.temp(valid.shape[0], 2)
    for axis in range(2):
        value = stretch.cols(axis)
        cx.issue('mul', value, alpha.cols(axis), moisture)
        cx.issue('offset', value, value, 1.)
        negative = cx.binary('neg', value)
        _require(cx, valid, cx.binary('lt', negative, 0.))
        cx.release(negative)
    _release(cx, moisture, alpha)
    for edge in edges:
        cx.issue('mul', edge.cols(0, 2), edge.cols(0, 2), stretch)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    area = cx.binary('abs', det)
    lengths = [_norm(cx, edge) for edge in edges]
    threshold = cx.binary('mul', *lengths)
    cx.issue('scale', threshold, threshold, 2.**-23)
    _require(cx, valid, cx.binary('greater', area, threshold))
    _release(cx, det, cross, area, *lengths, threshold)
    metric = cx.temp(valid.shape[0], 4)
    for col, left, right in ((0, first, first), (1, first, second), (3, second, second)):
        _products(cx, metric.cols(col), [(left.cols(axis), right.cols(axis)) for axis in range(2)])
    cx.issue('copy', metric.cols(2), metric.cols(1))
    result = _masked(cx, valid, stretch), _masked(cx, valid, metric)
    _release(cx, stretch, metric, *edges)
    return result


def _membrane(cx, faces):
    fields = cx.fields
    water, material = fields['moisture'], fields['material']
    valid = cx.binary('copy', fields['enabled'])
    points = [gather_static(cx, fields['position'], indices) for indices in faces.T]
    _finite(cx, valid, fields['reference'], water, material.cols(0, 2), *points)
    _require(cx, valid, cx.binary('ge', water, 0.))
    dry = _masked(cx, valid, fields['reference'])
    edges, inverse, area, usable = _baseline(cx, dry)
    _require(cx, valid, usable)
    stretch, metric = _swelling(cx, edges, valid, water, material)
    vectors = []
    for point in points[1:]:
        cx.issue('sub', point, point, points[0])
        vectors.append(_masked(cx, valid, point))
    _release(cx, *points)
    gradient = [_combine(cx, vectors, inverse.cols(axis), inverse.cols(axis + 2)) for axis in range(2)]
    stiffness = _masked(cx, valid, material.cols(2, 3))
    strain, stress, energy = _elastic(cx, gradient, stretch, stiffness, area)
    _release(cx, *vectors, stiffness, strain)
    traction = [_combine(cx, gradient, stress.cols(axis), stress.cols(axis + 2)) for axis in range(2)]
    _release(cx, *gradient, stress)
    cx.issue('neg', area, area)
    ends = []
    for col in (0, 2):
        load = _combine(cx, traction, inverse.cols(col), inverse.cols(col + 1))
        ends.append(_scale(cx, area, load))
        cx.release(load)
    _release(cx, *traction, inverse, area)
    origin = cx.binary('add', *ends)
    cx.issue('neg', origin, origin)
    force = _join(cx, origin, *ends)
    _release(cx, origin, *ends)
    return metric, energy, force, valid, dry, stretch


def _ratio(cx, dry, stretch, sides, corners, valid):
    edge = cx.temp(len(sides), 3)
    cx.issue('fill', edge, edge, 0.)
    for row, (face, pair) in enumerate(zip(sides, corners, strict=True)):
        uv = dry.rows(int(face), 1)
        cx.issue('sub', edge.rows(row, 1).cols(0, 2), uv.cols(2 * int(pair[1]), 2), uv.cols(2 * int(pair[0]), 2))
    length = _norm(cx, edge)
    scale = gather_static(cx, stretch, sides)
    cx.issue('mul', edge.cols(0, 2), edge.cols(0, 2), scale)
    ratio = _norm(cx, edge)
    inverse = _inverse(cx, length, valid)
    cx.issue('mul', ratio, ratio, inverse)
    _release(cx, edge, length, scale, inverse)
    return ratio


def _bend(cx, seams, nodes, corners, face_valid, dry, stretch):
    params = cx.fields['spring']
    valid = cx.binary('copy', cx.fields['released'])
    cx.issue('lt', valid, valid, .5)
    for indices in seams[:, 2:].T:
        _require(cx, valid, gather_static(cx, face_valid, indices))
    frames = []
    for side in range(2):
        points = []
        for indices in nodes[:, side].T:
            raw = gather_static(cx, cx.fields['position'], indices)
            points.append(_masked(cx, valid, raw))
            cx.release(raw)
        frames.append(_geometry(cx, *points, valid))
    along, up, factors = [], [], []
    for edge, arm, area, length, size in frames:
        inv_length, inv_size = _inverse(cx, length, valid), _inverse(cx, size, valid)
        along.append(_scale(cx, inv_length, edge))
        up.append(_scale(cx, inv_size, area))
        factors.append((arm, length, inv_length, inv_size))
        _release(cx, edge, area, size)
    tangent, normal, angle, axis = _align(cx, along, up, valid)
    _release(cx, tangent, normal)
    left, right = [_ratio(cx, dry, stretch, seams[:, side + 2], corners[:, side], valid) for side in range(2)]
    cx.issue('sub', right, right, left)
    cx.issue('mul', right, right, params.cols(0))
    natural = _target(cx, params.cols(2), right, valid)
    _release(cx, left, right)
    error = cx.binary('sub', angle, natural)
    _principal(cx, error)
    spring = cx.select(valid, params.cols(1), 0.)
    torque = cx.binary('mul', spring, error)
    energy = cx.binary('mul', error, error)
    cx.issue('mul', energy, energy, spring)
    cx.issue('scale', energy, energy, .5)
    cx.issue('neg', torque, torque)
    _release(cx, spring, error)
    moments, forces = [], []
    for side, couple in enumerate((cx.binary('neg', axis), axis)):
        moments.append(_scale(cx, torque, couple))
        gradients = _gradient(cx, couple, along[side], up[side], *factors[side])
        forces.extend(_scale(cx, torque, gradient) for gradient in gradients)
        _release(cx, couple, *gradients, along[side], up[side], *factors[side])
    moment, force = _join(cx, *moments), _join(cx, *forces)
    _release(cx, torque, *moments, *forces)
    return natural, angle, energy, moment, force, valid


def _accumulate(cx, total, indices, forces):
    for row, vertices in enumerate(indices):
        for corner, vertex in enumerate(vertices.flat):
            dest = total.rows(int(vertex), 1)
            cx.issue('add', dest, dest, forces.rows(row, 1).cols(3 * corner, 3))


def _mask(cx, valid):
    mask = cx.temp(valid.shape[0], 1, nl.int32)
    cx.issue('copy', mask, valid)
    cx.release(valid)
    return mask


def emit(cx, faces, seams):
    """Only static incidence is specialized; inputs remain borrowed in cx.fields."""
    nodes, corners = edge_frames(faces, seams)
    metric, energy, force, face_valid, dry, stretch = _membrane(cx, faces)
    total = cx.binary('fill', cx.fields['position'], 0.)
    _accumulate(cx, total, faces, force)
    bending = ()
    if len(seams):
        *bending, valid = _bend(cx, seams, nodes, corners, face_valid, dry, stretch)
        _accumulate(cx, total, nodes, bending[-1])
    _release(cx, dry, stretch)
    reaction = _masked(cx, cx.fields['fixed'], total)
    cx.issue('neg', reaction, reaction)
    result = metric, energy, force, _mask(cx, face_valid), *bending, total, reaction
    return (*result, _mask(cx, valid)) if len(seams) else result


def build(m=None, G=1, *, vertices=None, faces=None, seams=None):
    if m is not None:
        vertices, faces, seams = m.vertices, m.faces, m.seams
    faces, seams = _topology(faces, vertices), np.asarray(seams)
    cx = Context(G)
    sizes = dict(position=(vertices, 3), moisture=(len(faces), 1), fixed=(vertices, 1), enabled=(len(faces), 1),
                 reference=(len(faces), 6), material=(len(faces), 5))
    if len(seams):
        sizes.update(released=(len(seams), 1), spring=(len(seams), 3))
    masks = ('fixed', 'enabled', 'released')
    for name, size in sizes.items():
        cx.fields[name] = cx.temp(*size, nl.int32 if name in masks else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, faces, seams))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, moisture, fixed, enabled, reference, material, released=None, spring=None):
        inputs = (position, moisture, fixed, enabled, reference, material)
        if released is not None:
            inputs = (*inputs, released, spring)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    names = BINDING.writes if len(seams) else BINDING.writes[:4] + BINDING.writes[9:11]
    types = tuple(np.int32 if name in masks else np.float32 for name in sizes)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(sizes)], types, tuple(sizes), names)


def cloth_hygro_seam(reference, position, faces, seams, moisture, alpha_warp, alpha_weft,
                     warp, weft, shear, coupling, stiffness, rest_angle=0., fixed=False,
                     enabled=True, released=False, *, G=1, launch=None):
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if any(value.dtype != np.float32 for value in (position, reference, moisture)):
        raise TypeError('expected float32 coordinates and moisture')
    count, vertices = position.shape[:2]
    faces, seams = _topology(faces, vertices), np.asarray(seams)
    edge_frames(faces, seams)
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    triangles, hinges = (count, len(faces)), (count, len(seams))
    if reference.shape != (len(faces), 3, 2) or moisture.shape != triangles:
        raise ValueError('expected dry UVs and per-face moisture')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    enabled, released = np.broadcast_to(enabled, triangles), np.broadcast_to(released, hinges)
    if any(value.dtype != np.bool_ for value in (fixed, enabled, released)):
        raise TypeError('expected boolean masks')

    def pack(shape, *values):
        return np.stack([np.broadcast_to(np.asarray(value, np.float32), shape) for value in values], axis=-1)

    material = pack(triangles, alpha_warp, alpha_weft, warp, weft, shear)
    spring = pack(hinges, coupling, stiffness, rest_angle)
    data = SimpleNamespace(nenv=count, position=position, moisture=moisture, fixed=fixed, enabled=enabled,
                           released=released, reference=np.broadcast_to(reference, (*triangles, 3, 2)),
                           material=material, spring=spring)
    sizes = ((*triangles, 2, 2), triangles, (*triangles, 3, 3), triangles, hinges, hinges, hinges,
             (*hinges, 2, 3), (*hinges, 2, 3, 3), position.shape, position.shape, hinges)
    result = ClothHygroSeam(*(np.zeros(size, bool if name in ('face_valid', 'valid') else np.float32)
                              for name, size in zip(BINDING.writes, sizes, strict=True)))
    if not count or not len(faces):
        return result
    program = build(G=G, vertices=vertices, faces=faces, seams=seams)
    for batch, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        start = batch * 128 * G
        for name, value in zip(program.output_names, outputs, strict=True):
            dest = getattr(result, name)[start:start + 128 * G]
            dest[:] = value.reshape(128 * G, *dest.shape[1:])[:len(dest)]
    if any(not isfinite(value) or value < 0 for value in material[result.face_valid, 2:].flat):
        raise ValueError('expected finite nonnegative stiffness')
    if any(not isfinite(value) for value in spring[result.valid].flat) or (spring[result.valid, 1] < 0).any():
        raise ValueError('expected finite seam parameters and nonnegative stiffness')
    return result
