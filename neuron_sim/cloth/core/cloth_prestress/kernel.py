"""Orthotropic cloth prestress on resident face and vertex tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_strain
from neuron_sim.types import Binding


class ClothPrestress(NamedTuple):
    target_metric: np.ndarray
    strain: np.ndarray
    elastic_strain: np.ndarray
    tension: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_prestress', ('reference', 'current', 'material', 'fixed'), ClothPrestress._fields)


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _cut(cx, reference):
    edges = []
    lengths = []
    for offset in (2, 4):
        edge = cx.temp(reference.shape[0], 3)
        cx.issue('sub', edge.cols(0, 2), reference.cols(offset, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
        edges.append(edge)
        lengths.append(_norm(cx, edge))
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    area = cx.binary('abs', det)
    threshold = cx.binary('mul', *lengths)
    _release(cx, *lengths)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    valid = cx.binary('greater', area, threshold)
    cx.release(threshold)
    cx.issue('scale', area, area, -.5)
    inverse_det = emit_recip_or(cx, det, valid, 0., seed=_seed, steps=0)
    cx.release(det)
    adj = _join(cx, second.cols(1), second.cols(0), first.cols(1), first.cols(0))
    _release(cx, *edges)
    cx.issue('neg', adj.cols(1, 2), adj.cols(1, 2))
    inverse = _scale(cx, inverse_det, adj)
    _release(cx, adj, inverse_det)
    return inverse, area, valid


def _rest(cx, material, inverse, valid):
    warp, weft, skew = (material.cols(index) for index in (3, 4, 5))
    shift = cx.binary('mul', skew, weft)
    metric = cx.temp(material.shape[0], 4)
    cx.issue('mul', metric.cols(0), warp, warp)
    cx.issue('mul', metric.cols(1), warp, shift)
    cx.issue('copy', metric.cols(2), metric.cols(1))
    _products(cx, metric.cols(3), ((shift, shift), (weft, weft)))
    cx.release(shift)
    masked = _scale(cx, valid, metric)
    cx.release(metric)
    scales = emit_recip(cx, material.cols(3, 2), seed=_seed, steps=0)
    negative = cx.binary('neg', skew)
    unskew = cx.binary('mul', negative, scales.cols(0))
    cx.release(negative)
    basis = cx.temp(*inverse.shape)
    for row in (0, 2):
        cx.issue('mul', basis.cols(row), inverse.cols(row), scales.cols(0))
        _products(cx, basis.cols(row + 1), ((inverse.cols(row), unskew), (inverse.cols(row + 1), scales.cols(1))))
    _release(cx, scales, unskew)
    return masked, basis


def _gradient(cx, first, second, basis):
    gradient = cx.temp(first.shape[0], 6)
    for axis in range(3):
        for col in range(2):
            _products(cx, gradient.cols(2 * axis + col),
                      ((first.cols(axis), basis.cols(col)), (second.cols(axis), basis.cols(col + 2))))
    return gradient


def _loads(cx, elastic, tension, basis, negative_area):
    rows = elastic.shape[0]
    stress = cx.temp(rows, 6)
    for axis in range(3):
        for col, pair in enumerate(((0, 2), (2, 1))):
            _products(cx, stress.cols(2 * axis + col),
                      ((elastic.cols(2 * axis + index), tension.cols(mode)) for index, mode in enumerate(pair)))
    forces = cx.temp(rows, 9)
    for corner in range(2):
        for axis in range(3):
            end = forces.cols(3 * (corner + 1) + axis)
            _products(cx, end, ((basis.cols(2 * corner + col), stress.cols(2 * axis + col)) for col in range(2)))
            cx.issue('mul', end, end, negative_area)
    cx.release(stress)
    origin = forces.cols(0, 3)
    cx.issue('add', origin, forces.cols(3, 3), forces.cols(6, 3))
    cx.issue('neg', origin, origin)
    return forces


def emit(cx, faces, reference, current, material, fixed):
    """Borrow UV corners, positions, six material columns and int32 fixed flags."""
    inverse, negative_area, valid = _cut(cx, reference)
    metric, basis = _rest(cx, material, inverse, valid)
    origin = gather_static(cx, current, faces[:, 0])
    edges = []
    for corner in (1, 2):
        edge = gather_static(cx, current, faces[:, corner])
        cx.issue('sub', edge, edge, origin)
        edges.append(edge)
    cx.release(origin)
    gradient = _gradient(cx, *edges, inverse)
    strain = emit_strain(cx, gradient, valid)
    _release(cx, inverse, gradient)
    elastic = _gradient(cx, *edges, basis)
    _release(cx, *edges)
    elastic_strain = emit_strain(cx, elastic, valid)
    modes = _join(cx, elastic_strain.cols(0), elastic_strain.cols(3), elastic_strain.cols(1))
    cx.issue('scale', modes.cols(2), modes.cols(2), 2.)
    tension = cx.binary('mul', material.cols(0, 3), modes)
    energy = emit_dot3(cx, tension, modes)
    cx.release(modes)
    cx.issue('scale', energy, energy, -.5)
    cx.issue('mul', energy, energy, negative_area)
    forces = _loads(cx, elastic, tension, basis, negative_area)
    _release(cx, elastic, basis, negative_area)
    nodes = cx.temp(*current.shape)
    cx.issue('fill', nodes, nodes, 0.)
    for row, face in enumerate(faces):
        for corner, vertex in enumerate(face):
            scatter_add_static(cx, nodes, (vertex,), forces.rows(row, 1).cols(3 * corner, 3))
    reaction = cx.temp(*current.shape)
    cx.issue('fill', reaction, reaction, 0.)
    negative = cx.binary('neg', nodes)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fixed)
    cx.release(negative)
    return metric, strain, elastic_strain, tension, energy, forces, nodes, reaction, valid


def build(m=None, G=1, *, faces, vertices):
    """Specialize only the connectivity and tile sizes, not the frame values."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if (faces < 0).any() or (faces >= vertices).any():
        raise IndexError('face vertex out of bounds')
    if m is not None:
        key = (__name__, G, vertices, tuple(map(tuple, faces)))
        return m.cache(key, lambda: build(G=G, faces=faces, vertices=vertices))
    cx = Context(G)
    inputs = (cx.temp(len(faces), 6), cx.temp(vertices, 3), cx.temp(len(faces), 6), cx.temp(vertices, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, faces, *inputs))
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, current, material, fixed):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((reference, current, material, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:4], (np.float32, np.float32, np.float32, np.int32))


def cloth_prestress(reference, current, faces, warp, weft, shear, warp_scale=1, weft_scale=1,
                    initial_shear=0, fixed=False, *, G=1):
    """Simulate float32 positions (E,V,3) with per-vertex or per-corner UVs."""
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if current.dtype != np.float32 or reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    nenv, vertices = current.shape[:2]
    program = build(G=G, faces=faces, vertices=vertices)
    rows = len(faces)
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    if reference.shape != (rows, 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    fixed = np.broadcast_to(fixed, (nenv, vertices))
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    params = (warp, weft, shear, warp_scale, weft_scale, initial_shear)
    material = np.stack([np.broadcast_to(np.asarray(value, np.float32), (nenv, rows)) for value in params], axis=-1)
    if not np.isfinite(material).all() or (material[..., :3] < 0).any() or (material[..., 3:5] <= 0).any():
        raise ValueError('expected finite parameters, nonnegative stiffness and positive scales')
    data = SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, (nenv, rows, 3, 2)), current=current,
                           material=material, fixed=fixed)
    shapes = [(rows, 2, 2)] * 3 + [(rows, 3), (rows,), (rows, 3, 3), (vertices, 3), (vertices, 3), (rows,)]
    outputs = [np.zeros((nenv, *shape), np.float32) for shape in shapes]
    if rows:
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, result in zip(outputs, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = result.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return ClothPrestress(*outputs[:-1], outputs[-1].astype(bool))
