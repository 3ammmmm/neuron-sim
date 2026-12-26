"""External mesh frames. Only connectivity and vertex count are bound at build time."""

from dataclasses import dataclass
from operator import index
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class RenderDeformedMesh(NamedTuple):
    position: np.ndarray
    normal: np.ndarray
    world_aabb: np.ndarray
    valid: np.ndarray
    face_valid: np.ndarray
    normal_valid: np.ndarray


BINDING = Binding('render_deformed_mesh', ('local', 'transform', 'visible'), RenderDeformedMesh._fields)


def _extreme(cx, source, maximum):
    """Pairwise reduction over rows, carrying an unmatched row to the next level."""
    current = source
    while current.shape[0] > 1:
        count, width = current.shape
        half = count // 2
        left, right = current.rows(0, half), current.rows(half, half)
        mask = cx.binary('greater', left, right)
        result = cx.temp(count - half, width)
        target = result.rows(0, half)
        cx.issue('copy', target, right if maximum else left)
        cx.issue('copy_if', target, left if maximum else right, mask)
        if count % 2:
            cx.issue('copy', result.rows(half, 1), current.rows(count - 1, 1))
        cx.release(mask)
        if current is not source:
            cx.release(current)
        current = result
    return current if current is not source else cx.binary('copy', source)


def _sanitize(cx, data, valid):
    exponent = cx.binary('mask_bits', data, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    cx.release(exponent)
    clean = cx.select(finite, data, 0.)
    rows = cx.temp(data.shape[0], 1)
    cx.issue('min_cols', rows, finite)
    cx.release(finite)
    all_finite = _extreme(cx, rows, False)
    cx.issue('mul', valid, valid, all_finite)
    cx.release(rows)
    cx.release(all_finite)
    return clean


def _nonzero(cx, vector):
    magnitude = cx.binary('abs', vector)
    cx.issue('neg', magnitude, magnitude)
    negative = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', negative, magnitude)
    cx.release(magnitude)
    mask = cx.binary('lt', negative, 0.)
    cx.issue('neg', negative, negative)
    return mask, negative


def _positions(cx, local, matrix, valid):
    bottom = matrix.cols(12, 4)
    expected = cx.binary('fill', bottom, 0.)
    cx.issue('fill', expected.cols(3), expected.cols(3), 1.)
    delta = cx.binary('sub', bottom, expected)
    bad, magnitude = _nonzero(cx, delta)
    cx.issue('mul', bad, valid, bad)
    cx.issue('sub', valid, valid, bad)
    for tile in (expected, delta, bad, magnitude):
        cx.release(tile)
    cross = _math.emit_cross(cx, matrix.cols(4, 3), matrix.cols(8, 3))
    det = _math.emit_dot3(cx, matrix.cols(0, 3), cross)
    cx.release(cross)
    cx.issue('abs', det, det)
    zero = cx.binary('fill', det, 0.)
    cx.issue('greater', det, det, zero)
    cx.issue('mul', valid, valid, det)
    cx.release(det)
    cx.release(zero)

    points = cx.temp(*local.shape)
    ones = cx.binary('fill', local.cols(0), 1.)
    for axis in range(3):
        target = points.cols(axis)
        cx.issue('mul_rows', target, local.cols(0), matrix.cols(4 * axis))
        for col in (1, 2, 3):
            source = ones if col == 3 else local.cols(col)
            term = cx.binary('mul_rows', source, matrix.cols(4 * axis + col))
            cx.issue('add', target, target, term)
            cx.release(term)
    clean = _sanitize(cx, points, valid)
    cx.release(points)
    cx.issue('mul_rows', ones, ones, valid)
    for axis in range(3):
        cx.issue('mul', clean.cols(axis), clean.cols(axis), ones)
    cx.release(ones)
    return clean


def _normals(cx, points, corners):
    total = cx.binary('fill', points, 0.)
    if corners[0]:
        origin, left, right = (_conv.gather_static(cx, points, ids) for ids in corners)
        cx.issue('sub', left, left, origin)
        cx.issue('sub', right, right, origin)
        area = _math.emit_cross(cx, left, right)
        for tile in (origin, left, right):
            cx.release(tile)
        faces, magnitude = _nonzero(cx, area)
        cx.release(magnitude)
        for ids in corners:
            _conv.scatter_add_static(cx, total, ids, area)
        cx.release(area)
    else:
        faces = cx.binary('fill', points.rows(0, 1).cols(0), 0.)
    mask, scale = _nonzero(cx, total)
    safe = cx.select(mask, scale, 1.)
    cx.release(scale)
    tiny = cx.binary('lt', safe, 2.**-126)
    huge = cx.binary('ge', safe, 2.**125)
    factor = cx.binary('fill', safe, 1.)
    for condition, value in ((tiny, 2.**24), (huge, 2.**-24)):
        adjust = cx.binary('fill', safe, value)
        cx.issue('copy_if', factor, adjust, condition)
        cx.release(adjust)
        cx.release(condition)
    cx.issue('mul', safe, safe, factor)
    reciprocal = emit_recip(cx, safe)
    cx.release(safe)
    for axis in range(3):
        component = total.cols(axis)
        cx.issue('mul', component, component, factor)
        cx.issue('mul', component, component, reciprocal)
    cx.release(factor)
    cx.release(reciprocal)
    squared = _math.emit_dot3(cx, total, total)
    length2 = cx.select(mask, squared, 1.)
    cx.release(squared)
    inverse = emit_rsqrt(cx, length2)
    cx.release(length2)
    for axis in range(3):
        cx.issue('mul', total.cols(axis), total.cols(axis), inverse)
    cx.release(inverse)
    return total, faces, mask


def emit(cx, corners, vertices):
    """Emit one instance across [128,G] environments; inputs are borrowed."""
    valid = cx.binary('copy', cx.fields['visible'])
    if not vertices:
        cx.issue('fill', valid, valid, 0.)
    local = _sanitize(cx, cx.fields['local'], valid)
    matrix = _sanitize(cx, cx.fields['transform'], valid)
    points = _positions(cx, local, matrix, valid)
    cx.release(local)
    cx.release(matrix)
    lower = _extreme(cx, points, False)
    upper = _extreme(cx, points, True)
    bounds = cx.temp(1, 6)
    cx.issue('add', bounds.cols(0, 3), lower, upper)
    cx.issue('sub', bounds.cols(3, 3), upper, lower)
    cx.issue('scale', bounds, bounds, .5)
    cx.release(lower)
    cx.release(upper)
    normals, faces, active = _normals(cx, points, corners)
    outputs = [points, normals, bounds]
    for mask in (valid, faces, active):
        physical = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', physical, mask)
        outputs.append(physical)
        cx.release(mask)
    return outputs


@dataclass(kw_only=True)
class MeshKernel(_conv.Kernel):
    vertices: int
    faces: int

    def simulate(self, local, transform, visible=None):
        return self.run(local, transform, visible, self.simulate_batch)

    def run(self, local, transform, visible, launch):
        if local.ndim != 3 or local.shape[1:] != (self.vertices, 3):
            raise ValueError('expected local (E,V,3) matching topology')
        if transform.ndim != 4 or len(transform) != len(local) or transform.shape[2:] not in ((3, 4), (4, 4)):
            raise ValueError('expected transform (E,I,3,4) or (E,I,4,4)')
        if local.dtype != np.float32 or transform.dtype != np.float32:
            raise TypeError('mesh kernels require float32')
        shape = transform.shape[:2]
        if visible is None:
            visible = np.ones(shape, np.bool_)
        if visible.shape != shape or visible.dtype != np.bool_:
            raise ValueError('expected boolean visible (E,I)')
        tails = ((self.vertices, 3), (self.vertices, 3), (6,), (), (self.faces,), (self.vertices,))
        result = RenderDeformedMesh(*(np.empty((*shape, *tail), np.float32 if num < 3 else np.bool_)
                                      for num, tail in enumerate(tails)))
        batch = 128 * self.G
        for start in range(0, len(local), batch):
            count = min(len(local) - start, batch)
            indices = np.arange(start, start + batch)
            indices[count:] = 0
            points = local[indices] if self.vertices else np.zeros((batch, 1, 3), np.float32)
            for instance in range(shape[1]):
                matrix = transform[indices, instance]
                if matrix.shape[1] == 3:
                    padded = np.zeros((batch, 4, 4), np.float32)
                    padded[:, :3] = matrix
                    padded[:, 3, 3] = 1
                    matrix = padded
                fields = (points, matrix, visible[indices, instance])
                args = tuple(np.ascontiguousarray(field, dtype).reshape(size)
                             for field, dtype, size in zip(fields, self.dtypes, self.shapes, strict=True))
                for dst, src in zip(result, launch(*args), strict=True):
                    if dst.size:
                        dst[start:start + count, instance] = src.reshape(batch, *dst.shape[2:])[:count]
        return result


def build(m=None, G=1, *, vertices, tri):
    """Bind external topology, independent of the optional simulation model."""
    vertices = index(vertices)
    if vertices < 0 or tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu':
        raise ValueError('expected vertex count and integer tri (T,3)')
    corners = tuple(tuple(map(int, column)) for column in tri.T)
    if any(vertex < 0 or vertex >= vertices for ids in corners for vertex in ids):
        raise ValueError('triangle vertex out of range')
    if m is not None:
        return m.cache((__name__, G, vertices, corners), lambda: _build(G, vertices, corners))
    return _build(G, vertices, corners)


def _build(group, vertices, corners):
    cx = _conv.Context(group)
    cx.fields['local'] = cx.temp(max(vertices, 1), 3)
    cx.fields['transform'] = cx.temp(1, 16)
    cx.fields['visible'] = cx.temp(1, 1, nl.int32)
    targets = tuple(tile.slot for tile in emit(cx, corners, vertices))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(cx.fields) + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(local, transform, visible):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((local, transform, visible)):
            nisa.dma_copy(dst=slots[num], src=field)
        _conv.execute_ops(slots, ops)
        result = tuple(nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm) for slot in targets)
        for num, slot in enumerate(targets):
            nisa.dma_copy(dst=result[num], src=slots[slot])
        return result

    return MeshKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:3], (np.float32, np.float32, np.int32), vertices=vertices, faces=len(corners[0]))


def render_deformed_mesh(local, tri, transform, visible=None):
    if local.ndim != 3:
        raise ValueError('expected local (E,V,3)')
    return build(vertices=local.shape[1], tri=tri).simulate(local, transform, visible)
