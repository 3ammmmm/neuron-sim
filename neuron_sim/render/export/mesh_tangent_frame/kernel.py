"""Per-corner tangent frames with static connectivity and live mesh attributes."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class MeshTangentFrame(NamedTuple):
    tangent: np.ndarray
    handedness: np.ndarray
    valid: np.ndarray


BINDING = Binding('mesh_tangent_frame', ('position', 'normal', 'uv'), MeshTangentFrame._fields)


def _select_rows(cx, mask, value, other=0.):
    wide = _join(cx, *([mask] * value.shape[1]))
    result = cx.select(wide, value, other)
    cx.release(wide)
    return result


def _finite(cx, value):
    magnitude = cx.binary('abs', value)
    cx.issue('lt', magnitude, magnitude, float('inf'))
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, magnitude)
    cx.release(magnitude)
    return result


def _rescale(cx, vector):
    negative = cx.binary('abs', vector)
    cx.issue('neg', negative, negative)
    size = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', size, negative)
    cx.release(negative)
    cx.issue('neg', size, size)
    positive = cx.binary('ge', size, 2.**-149)
    safe = cx.select(positive, size, 1.)
    _release(cx, size, positive)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    return _scale(cx, inverse, vector), inverse


def _unit(cx, vector):
    scaled, inverse = _rescale(cx, vector)
    cx.release(inverse)
    square = emit_dot3(cx, scaled, scaled)
    positive = cx.binary('ge', square, 0.5)
    safe = cx.select(positive, square, 1.)
    factor = emit_rsqrt(cx, safe)
    result = _scale(cx, factor, scaled)
    _release(cx, scaled, square, positive, safe, factor)
    return result


def _regular(cx, value):
    magnitude = cx.binary('abs', value)
    bound = cx.binary('fill', value, 2.**-23)
    mask = cx.binary('greater', magnitude, bound)
    _release(cx, magnitude, bound)
    return mask


def _gradients(cx, position, uv, vertices):
    points = [gather_static(cx, position, vertices[offset::3]) for offset in range(3)]
    finite = _finite(cx, uv)
    for point in points:
        mask = _finite(cx, point)
        cx.issue('mul', finite, finite, mask)
        cx.release(mask)
    coords = _select_rows(cx, finite, uv)
    origin = _select_rows(cx, finite, points[0])
    edges, delta, rhs = [], [], []
    for index in (1, 2):
        edge = _select_rows(cx, finite, points[index])
        cx.issue('sub', edge, edge, origin)
        direction, inverse = _rescale(cx, edge)
        cx.release(inverse)
        edges.append(direction)
        change = cx.binary('sub', coords.cols(index * 2, 2), coords.cols(0, 2))
        unit, inverse = _rescale(cx, change)
        delta.append(unit)
        rhs.append(_scale(cx, inverse, edge))
        _release(cx, edge, change, inverse)
    _release(cx, *points, coords, origin, finite)
    area = emit_cross(cx, *edges)
    _release(cx, *edges)
    first, second = delta
    det = cx.binary('mul', first.cols(0), second.cols(1))
    term = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, term)
    cx.release(term)
    regular = _regular(cx, det)
    inverse = emit_recip_or(cx, det, regular, 0.)
    gradients = []
    for column, left, right in ((1, 0, 1), (0, 1, 0)):
        positive = _scale(cx, delta[right].cols(column), rhs[left])
        negative = _scale(cx, delta[left].cols(column), rhs[right])
        cx.issue('sub', positive, positive, negative)
        gradients.append(_scale(cx, inverse, positive))
        _release(cx, positive, negative)
    packed = _join(cx, *gradients)
    _release(cx, *gradients, *delta, *rhs, inverse)
    return area, det, regular, packed


def _accumulate(cx, gradient, active, mirrored, groups):
    bins = []
    for side in (0, 1):
        enabled = cx.binary('ge' if side else 'lt', mirrored, 0.5)
        cx.issue('mul', enabled, enabled, active)
        contribution = _select_rows(cx, enabled, gradient)
        sums = cx.temp(max(groups) + 1, 6)
        cx.issue('fill', sums, sums, 0.)
        scatter_add_static(cx, sums, groups, contribution)
        bins.append(gather_static(cx, sums, groups))
        _release(cx, sums, contribution, enabled)
    result = _select_rows(cx, mirrored, bins[1], bins[0])
    _release(cx, *bins)
    return result


def emit(cx, position, normal, uv, vertices, groups):
    """Borrow vertex/face tiles and return tangent, sign and mask in corner order."""
    faces = tuple(index // 3 for index in range(len(vertices)))
    area, det, regular, packed = _gradients(cx, position, uv, vertices)
    normals = gather_static(cx, normal, vertices)
    finite = _finite(cx, normals)
    clean = _select_rows(cx, finite, normals)
    axis = _unit(cx, clean)
    _release(cx, normals, finite, clean)
    expanded = gather_static(cx, area, faces)
    facing = emit_dot3(cx, expanded, axis)
    active = gather_static(cx, regular, faces)
    usable = _regular(cx, facing)
    cx.issue('mul', active, active, usable)
    parity = gather_static(cx, det, faces)
    cx.issue('lt', parity, parity, 0.)
    cx.issue('lt', facing, facing, 0.)
    cx.issue('sub', parity, parity, facing)
    mirrored = cx.binary('abs', parity)
    _release(cx, expanded, area, regular, usable, det, parity, facing)
    gradient = gather_static(cx, packed, faces)
    sums = _accumulate(cx, gradient, active, mirrored, groups)
    _release(cx, gradient, packed, mirrored)
    along_u = _unit(cx, sums.cols(0, 3))
    along_v = _unit(cx, sums.cols(3, 3))
    perpendicular = emit_cross(cx, axis, along_u)
    orientation = emit_dot3(cx, perpendicular, along_v)
    _release(cx, sums, along_u, along_v)
    valid = _regular(cx, orientation)
    cx.issue('mul', valid, valid, active)
    positive = cx.binary('ge', orientation, 0.)
    cx.issue('scale', positive, positive, 2.)
    cx.issue('offset', positive, positive, -1.)
    sign = cx.select(valid, positive, 0.)
    projected = emit_cross(cx, perpendicular, axis)
    direction = _unit(cx, projected)
    tangent = _select_rows(cx, valid, direction)
    _release(cx, axis, perpendicular, orientation, active, positive, projected, direction)
    return tangent, sign, valid


def _topology(nvertex, tri, owner):
    if tri.ndim != 2 or tri.shape[1] != 3 or owner.shape != tri.shape:
        raise ValueError('expected (T,3) indices and owners')
    if tri.dtype.kind not in 'iu' or owner.dtype.kind not in 'iu':
        raise TypeError('expected integer indices and owners')
    if any(not 0 <= index < nvertex for index in tri.flat) or any(label < 0 for label in owner.flat):
        raise ValueError('invalid vertex index or negative owner')
    labels = {}
    groups = tuple(labels.setdefault(int(label), len(labels)) for label in owner.flat)
    return tuple(map(int, tri.flat)), groups


def build(m=None, G=1, *, nvertex, tri, owner):
    vertices, groups = _topology(nvertex, tri, owner)
    if not vertices:
        raise ValueError('cannot launch an empty mesh')
    if m is not None:
        return m.cache((__name__, G, nvertex, vertices, groups),
                       lambda: build(None, G, nvertex=nvertex, tri=tri, owner=owner))
    cx = Context(G)
    inputs = cx.temp(nvertex, 3), cx.temp(nvertex, 3), cx.temp(len(tri), 6)
    indices = tuple(tile.slot for tile in emit(cx, *inputs, vertices, groups))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, normal, uv):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=normal)
        nisa.dma_copy(dst=slots[2], src=uv)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:3])


def mesh_tangent_frame(position, normal, tri, uv, owner, *, G=1):
    """Simulate a float32 mesh, broadcasting shared UV coordinates over environments."""
    if position.ndim != 3 or position.shape[-1] != 3 or normal.shape != position.shape:
        raise ValueError('expected (E,V,3) positions and normals')
    if not position.dtype == normal.dtype == uv.dtype == np.float32:
        raise TypeError('expected float32 positions, normals and UVs')
    count, nvertex = position.shape[:2]
    shape = (count, *tri.shape)
    if uv.shape not in (tri.shape + (2,), shape + (2,)):
        raise ValueError('expected one UV pair per corner')
    if not count or not tri.size:
        _topology(nvertex, tri, owner)
        return MeshTangentFrame(np.empty((*shape, 3), np.float32), np.empty(shape, np.float32), np.empty(shape, bool))
    program = build(G=G, nvertex=nvertex, tri=tri, owner=owner)
    data = SimpleNamespace(nenv=count, position=position, normal=normal, uv=np.broadcast_to(uv, (*shape, 2)))
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    tangent, sign, valid = (np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
                            for parts in zip(*batches, strict=True))
    return MeshTangentFrame(tangent.reshape(*shape, 3), sign.reshape(shape), valid.reshape(shape).astype(bool))
