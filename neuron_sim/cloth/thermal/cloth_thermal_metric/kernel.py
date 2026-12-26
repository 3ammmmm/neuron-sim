"""Thermal membrane forces on a static triangle topology, batched over environments."""

from math import isfinite
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _products, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothThermalMetric(NamedTuple):
    face_temperature: np.ndarray
    stretch: np.ndarray
    reference_metric: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_thermal_metric', ('reference', 'position', 'temperature', 'material', 'fixed'),
                  ClothThermalMetric._fields)


def _baseline(cx, reference):
    edges = []
    lengths = []
    for offset in (2, 4):
        edge = cx.temp(reference.shape[0], 3)
        cx.issue('sub', edge.cols(0, 2), reference.cols(offset, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
        lengths.append(_norm(cx, edge))
        edges.append(edge)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    area = cx.binary('abs', det)
    threshold = cx.binary('mul', *lengths)
    cx.issue('scale', threshold, threshold, 2.**-23)
    valid = cx.binary('greater', area, threshold)
    _release(cx, threshold, *lengths)
    cx.issue('scale', area, area, .5)
    reciprocal = emit_recip_or(cx, det, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(det)
    inverse = cx.temp(reference.shape[0], 4)
    adjugate = (second.cols(1), second.cols(0), first.cols(1), first.cols(0))
    for index, entry in enumerate(adjugate):
        cx.issue('mul', inverse.cols(index), entry, reciprocal)
    cx.issue('neg', inverse.cols(1, 2), inverse.cols(1, 2))
    cx.release(reciprocal)
    return edges, inverse, area, valid


def _thermal(cx, faces, temperature, material, valid, edges):
    samples = [gather_static(cx, temperature, indices) for indices in faces.T]
    total = cx.binary('add', *samples[:2])
    cx.issue('add', total, total, samples[2])
    _release(cx, *samples)
    cx.issue('scale', total, total, 1 / 3)
    mean = cx.select(valid, total, 0.)
    cx.release(total)
    delta = cx.binary('sub', mean, material.cols(0))
    stretch = cx.temp(len(faces), 2)
    cx.issue('fill', stretch, stretch, 0.)
    for axis in range(2):
        value = cx.binary('mul', delta, material.cols(axis + 1))
        cx.issue('offset', value, value, 1.)
        cx.issue('copy_if', stretch.cols(axis), value, valid)
        cx.release(value)
    cx.release(delta)
    target = [cx.binary('mul', edge.cols(0, 2), stretch) for edge in edges]
    metric = cx.temp(len(faces), 4)
    for index, left, right in ((0, 0, 0), (1, 0, 1), (3, 1, 1)):
        _products(cx, metric.cols(index),
                  [(target[left].cols(axis), target[right].cols(axis)) for axis in range(2)])
    cx.issue('copy', metric.cols(2), metric.cols(1))
    _release(cx, *target, *edges)
    return mean, stretch, metric


def _combine(cx, vectors, first, second):
    result = _scale(cx, first, vectors[0])
    term = _scale(cx, second, vectors[1])
    cx.issue('add', result, result, term)
    cx.release(term)
    return result


def _elastic(cx, gradient, stretch, stiffness, area):
    rows = area.shape[0]
    strain, stress = cx.temp(rows, 4), cx.temp(rows, 4)
    for axis, col in enumerate((0, 3)):
        norm2 = emit_dot3(cx, gradient[axis], gradient[axis])
        rest = cx.binary('mul', stretch.cols(axis), stretch.cols(axis))
        cx.issue('sub', strain.cols(col), norm2, rest)
        _release(cx, norm2, rest)
    mixed = emit_dot3(cx, *gradient)
    for col in (1, 2):
        cx.issue('copy', strain.cols(col), mixed)
    cx.release(mixed)
    cx.issue('scale', strain, strain, .5)
    coupling = cx.binary('scale', stiffness.cols(2), 2.)
    for col, modulus in enumerate((stiffness.cols(0), coupling, coupling, stiffness.cols(1))):
        cx.issue('mul', stress.cols(col), strain.cols(col), modulus)
    cx.release(coupling)
    work = cx.binary('mul', stress, strain)
    energy = cx.temp(rows, 1)
    cx.issue('sum_cols', energy, work)
    cx.release(work)
    cx.issue('mul', energy, energy, area)
    cx.issue('scale', energy, energy, .5)
    return strain, stress, energy


def emit(cx, faces, reference, position, temperature, material, fixed):
    """Borrow packed input tiles. Return ten resident tiles in binding order."""
    edges, inverse, area, valid = _baseline(cx, reference)
    mean, stretch, metric = _thermal(cx, faces, temperature, material, valid, edges)
    corners = []
    for indices in faces.T:
        points = gather_static(cx, position, indices)
        corner = cx.binary('fill', points, 0.)
        for axis in range(3):
            cx.issue('copy_if', corner.cols(axis), points.cols(axis), valid)
        cx.release(points)
        corners.append(corner)
    for corner in corners[1:]:
        cx.issue('sub', corner, corner, corners[0])
    gradient = [_combine(cx, corners[1:], inverse.cols(axis), inverse.cols(axis + 2)) for axis in range(2)]
    _release(cx, *corners)
    stiffness = cx.temp(len(faces), 3)
    cx.issue('fill', stiffness, stiffness, 0.)
    for axis in range(3):
        cx.issue('copy_if', stiffness.cols(axis), material.cols(3 + axis), valid)
    strain, stress, energy = _elastic(cx, gradient, stretch, stiffness, area)
    cx.release(stiffness)
    traction = [_combine(cx, gradient, stress.cols(axis), stress.cols(axis + 2)) for axis in range(2)]
    _release(cx, *gradient)
    force = cx.temp(len(faces), 9)
    cx.issue('neg', area, area)
    for end in range(2):
        vector = _combine(cx, traction, inverse.cols(2 * end), inverse.cols(2 * end + 1))
        for axis in range(3):
            cx.issue('mul', force.cols(3 * (end + 1) + axis), area, vector.cols(axis))
        cx.release(vector)
    _release(cx, *traction, area, inverse)
    origin = force.cols(0, 3)
    cx.issue('add', origin, force.cols(3, 3), force.cols(6, 3))
    cx.issue('neg', origin, origin)
    nodes = cx.binary('fill', position, 0.)
    for row, triangle in enumerate(faces):
        for corner, vertex in enumerate(triangle):
            dest = nodes.rows(int(vertex), 1)
            cx.issue('add', dest, dest, force.rows(row, 1).cols(3 * corner, 3))
    reaction = cx.binary('fill', nodes, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), nodes.cols(axis), fixed)
    cx.issue('neg', reaction, reaction)
    return mean, stretch, metric, strain, stress, energy, force, nodes, reaction, valid


def _topology(faces, vertices):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if any(not 0 <= index < vertices for index in faces.flat):
        raise IndexError('face vertex out of bounds')
    return faces


def build(m=None, G=1, *, faces, vertices):
    """Specialize only the vertex count and face incidence, never a frame."""
    faces = _topology(faces, vertices)
    if m is not None:
        return m.cache((__name__, G, vertices, tuple(map(tuple, faces))),
                       lambda: build(G=G, faces=faces, vertices=vertices))
    cx = Context(G)
    inputs = (cx.temp(len(faces), 6), cx.temp(vertices, 3), cx.temp(vertices, 1),
              cx.temp(len(faces), 6), cx.temp(vertices, 1))
    indices = tuple(tile.slot for tile in emit(cx, faces, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, position, temperature, material, fixed):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((reference, position, temperature, material, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def prepare(reference, position, faces, temperature, reference_temperature, alpha_warp, alpha_weft,
            warp, weft, shear, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    if any(field.dtype != np.float32 for field in (reference, position, temperature)):
        raise TypeError('expected float32 coordinates and temperatures')
    nenv, vertices = temperature.shape
    faces = _topology(faces, vertices)
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    shape = (nenv, len(faces))
    params = (reference_temperature, alpha_warp, alpha_weft, warp, weft, shear)
    material = np.stack([np.broadcast_to(np.asarray(value, np.float32), shape) for value in params], axis=-1)
    return SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, (*shape, 3, 2)), position=position,
                           temperature=temperature, material=material, fixed=fixed)


_TAILS = ((), (2,), (2, 2), (2, 2), (2, 2), (), (3, 3), (3,), (3,), ())


def unpack(outputs, count):
    fields = [field.reshape(-1, field.shape[2], *tail)[:count] for field, tail in zip(outputs, _TAILS, strict=True)]
    fields[-1] = fields[-1].astype(bool)
    return ClothThermalMetric(*fields)


def cloth_thermal_metric(reference, position, faces, temperature, reference_temperature, alpha_warp, alpha_weft,
                         warp, weft, shear, fixed=False, *, G=1):
    """Simulate a float32 frame with vertex or per-corner UVs and broadcast material fields."""
    data = prepare(reference, position, faces, temperature, reference_temperature, alpha_warp, alpha_weft,
                   warp, weft, shear, fixed)
    vertices = position.shape[1]
    if not data.nenv or not len(faces):
        return ClothThermalMetric(*(np.zeros((data.nenv, vertices if index in (7, 8) else len(faces), *tail),
                                             bool if index == 9 else np.float32) for index, tail in enumerate(_TAILS)))
    program = build(G=G, faces=faces, vertices=vertices)
    chunks = [unpack(program.simulate_batch(*args), 128 * G) for args in program.batches(data)]
    result = ClothThermalMetric(*(np.concatenate(parts)[:data.nenv] for parts in zip(*chunks, strict=True)))
    stretch = result.stretch[result.valid]
    if any(not isfinite(value) or value <= 0 for value in stretch.flat):
        raise ValueError('expected finite positive thermal stretches')
    stiffness = data.material[result.valid, 3:]
    if (any(not isfinite(value) or value < 0 for value in stiffness.flat)
            or any(value > np.finfo(np.float32).max / 2 for value in stiffness[:, 2])):
        raise ValueError('expected finite nonnegative stiffness')
    return result
