"""Tension-only membranes with runtime connectivity and resident force assembly."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothTensionField(NamedTuple):
    principal_stress: np.ndarray
    major_projector: np.ndarray
    effective_stress: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_tension_field', ('reference', 'current', 'faces', 'stress'), ClothTensionField._fields)


def _length(cx, first, second):
    pair = cx.temp(first.shape[0], 3)
    cx.issue('fill', pair, pair, 0.)
    cx.issue('copy', pair.cols(0), first)
    cx.issue('copy', pair.cols(1), second)
    length = _norm(cx, pair)
    cx.release(pair)
    absolute = cx.binary('abs', first)
    other = cx.binary('abs', second)
    for axis, perpendicular in ((absolute, other), (other, absolute)):
        aligned = cx.binary('le', perpendicular, 0.)
        cx.issue('copy_if', length, axis, aligned)
        cx.release(aligned)
    _release(cx, absolute, other)
    return length


def _inverse(cx, value, valid):
    return emit_recip_or(cx, value, valid, 0., seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _geometry(cx, reference):
    first, second = (cx.binary('sub', reference.cols(start, 2), reference.cols(0, 2)) for start in (2, 4))
    du, dv = first.cols(0), first.cols(1)
    eu, ev = second.cols(0), second.cols(1)
    det = cx.binary('mul', du, ev)
    cross = cx.binary('mul', dv, eu)
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    area = cx.binary('abs', det)
    threshold = _length(cx, du, dv)
    length = _length(cx, eu, ev)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    valid = cx.binary('greater', area, threshold)
    _release(cx, threshold, length)
    reciprocal = _inverse(cx, det, valid)
    inverse = cx.temp(reference.shape[0], 4)
    for index, entry in enumerate((ev, eu, dv, du)):
        cx.issue('mul', inverse.cols(index), entry, reciprocal)
    cx.issue('neg', inverse.cols(1, 2), inverse.cols(1, 2))
    cx.issue('scale', area, area, -0.5)
    _release(cx, first, second, det, reciprocal)
    return inverse, area, valid


def _relax(cx, stress, valid):
    rows = stress.shape[0]
    along, shear, across = (cx.select(valid, stress.cols(index), 0.) for index in (0, 1, 3))
    mean = cx.binary('add', along, across)
    offset = cx.binary('sub', along, across)
    cx.issue('scale', mean, mean, 0.5)
    cx.issue('scale', offset, offset, 0.5)
    radius = _length(cx, offset, shear)
    principal = cx.temp(rows, 2)
    major, minor = principal.cols(0), principal.cols(1)
    cx.issue('add', major, mean, radius)
    cx.issue('sub', minor, mean, radius)
    zero = cx.binary('fill', mean, 0.)
    distinct = cx.binary('greater', radius, zero)
    tensile = cx.binary('greater', major, zero)
    both = cx.binary('ge', minor, 0.)
    _release(cx, zero, mean)
    inverse = _inverse(cx, radius, distinct)
    cx.release(radius)
    projector, effective = cx.temp(rows, 4), cx.temp(rows, 4)
    for index, entry in ((0, along), (1, shear), (3, across)):
        direction, result = projector.cols(index), effective.cols(index)
        component = cx.binary('mul', shear if index == 1 else offset, inverse)
        if index != 1:
            if index == 3:
                cx.issue('neg', component, component)
            cx.issue('offset', component, component, 1.)
            cx.issue('copy', direction, valid)
        else:
            cx.issue('fill', direction, direction, 0.)
        cx.issue('scale', component, component, 0.5)
        cx.issue('copy_if', direction, component, distinct)
        cx.issue('mul', component, major, direction)
        cx.issue('copy_if', component, entry, both)
        cx.issue('fill', result, result, 0.)
        cx.issue('copy_if', result, component, tensile)
        cx.release(component)
    for matrix in (projector, effective):
        cx.issue('copy', matrix.cols(2), matrix.cols(1))
    _release(cx, along, shear, across, offset, distinct, tensile, both, inverse)
    return principal, projector, effective


def _forces(cx, points, inverse, area, effective):
    rows = points.shape[0]
    force = cx.temp(rows, 9)
    edges = [cx.binary('sub', points.cols(start, 3), points.cols(0, 3)) for start in (3, 6)]
    gradient, piola = cx.temp(rows, 2), cx.temp(rows, 2)
    for axis in range(3):
        for col in range(2):
            _products(cx, gradient.cols(col), [(edge.cols(axis), inverse.cols(2 * row + col))
                                               for row, edge in enumerate(edges)])
        for col in range(2):
            _products(cx, piola.cols(col), [(gradient.cols(row), effective.cols(2 * row + col)) for row in range(2)])
        for row in range(2):
            end = force.cols(3 * (row + 1) + axis)
            _products(cx, end, [(inverse.cols(2 * row + col), piola.cols(col)) for col in range(2)])
            cx.issue('mul', end, end, area)
    cx.issue('add', force.cols(0, 3), force.cols(3, 3), force.cols(6, 3))
    cx.issue('neg', force.cols(0, 3), force.cols(0, 3))
    _release(cx, *edges, gradient, piola)
    return force


def _incidence(cx, faces, vertex):
    lower = cx.binary('ge', faces, vertex)
    upper = cx.binary('lt', faces, vertex + 1)
    cx.issue('mul', lower, lower, upper)
    cx.release(upper)
    return lower


def emit(cx, reference, current, faces, stress):
    """Borrow resident UVs, positions, int32 indices and stresses; return six live tiles."""
    rows, vertices = faces.shape[0], current.shape[0]
    inverse, area, valid = _geometry(cx, reference)
    principal, projector, effective = _relax(cx, stress, valid)
    points = cx.temp(rows, 9)
    cx.issue('fill', points, points, 0.)
    repeated = cx.temp(rows, 3)
    for vertex in range(vertices):
        mask = _incidence(cx, faces, vertex)
        for row in range(rows):
            cx.issue('copy', repeated.rows(row, 1), current.rows(vertex, 1))
        for corner in range(3):
            active = cx.binary('mul', mask.cols(corner), valid)
            xyz = _join(cx, active, active, active)
            cx.issue('copy_if', points.cols(3 * corner, 3), repeated, xyz)
            _release(cx, active, xyz)
        cx.release(mask)
    cx.release(repeated)
    force = _forces(cx, points, inverse, area, effective)
    _release(cx, points, inverse, area)
    nodes = cx.temp(vertices, 3)
    cx.issue('fill', nodes, nodes, 0.)
    for vertex in range(vertices):
        mask = _incidence(cx, faces, vertex)
        target = nodes.rows(vertex, 1)
        for corner in range(3):
            selected = mask.cols(corner)
            xyz = _join(cx, selected, selected, selected)
            contributions = cx.select(xyz, force.cols(3 * corner, 3), 0.)
            for row in range(rows):
                cx.issue('add', target, target, contributions.rows(row, 1))
            _release(cx, xyz, contributions)
        cx.release(mask)
    return principal, projector, effective, force, nodes, valid


def build(m=None, G=1, *, rows=1, vertices=3):
    if m is not None:
        return m.cache((__name__, G, rows, vertices), lambda: build(G=G, rows=rows, vertices=vertices))
    cx = Context(G)
    inputs = cx.temp(rows, 6), cx.temp(vertices, 3), cx.temp(rows, 3, nl.int32), cx.temp(rows, 4)
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, current, faces, stress):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((reference, current, faces, stress)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:4], (np.float32, np.float32, np.int32, np.float32))


def cloth_tension_field(reference, current, faces, stress, *, G=1):
    """Simulate float32 UV triangles and symmetric material stresses in batches of 128*G."""
    if current.ndim != 3 or current.shape[2] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    nenv, vertices, _ = current.shape
    rows = len(faces)
    if any(not 0 <= index < vertices for index in faces.flat):
        raise IndexError('face vertex out of bounds')
    if reference.shape != (rows, 3, 2) or stress.shape[-2:] != (2, 2):
        raise ValueError('expected UV triangles (face, 3, 2) and stress (..., 2, 2)')
    if any(array.dtype != np.float32 for array in (reference, current, stress)):
        raise TypeError('expected float32 coordinates and stress')
    batch_shape = (nenv, rows)
    data = SimpleNamespace(nenv=nenv, current=current, reference=np.broadcast_to(reference, (*batch_shape, 3, 2)),
                           faces=np.broadcast_to(faces, (*batch_shape, 3)),
                           stress=np.broadcast_to(stress, (*batch_shape, 2, 2)))
    tails = ((2,), (2, 2), (2, 2), (3, 3))
    result = ClothTensionField(*(np.zeros((*batch_shape, *tail), np.float32) for tail in tails),
                               np.zeros_like(current), np.zeros(batch_shape, bool))
    if rows and nenv:
        program = build(G=G, rows=rows, vertices=vertices)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for output, tile in zip(result, program.simulate_batch(*args), strict=True):
                chunk = output[start:start + 128 * G]
                chunk[:] = tile.reshape(128 * G, *output.shape[1:])[:len(chunk)]
        if not np.array_equal(data.stress[..., 0, 1][result.valid], data.stress[..., 1, 0][result.valid]):
            raise ValueError('expected symmetric stress')
    return result
