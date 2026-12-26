"""Inline convex face operations. One pair per invocation, [128,G,xyz,vertex].

Inputs are borrowed, outputs are whole caller-owned tiles. Use execute_ops to
lower a fused Context containing these emitters (it delegates ordinary ops).
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.convex_ccd.convex.static import PREVIOUS_OR_SELF
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding

BINDING = Binding('_convex', ('clipping_poly', 'subject_poly', 'clipping_norm', 'subject_norm',
                              'sep_axis', 'clipping_mask', 'subject_mask'), ('dist', 'pos', 'normal'))


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'convex_sqrt':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                            op=nl.sqrt, engine=nisa.engine.gpsimd)
        elif op in ('max8', 'find8'):
            for group in range(slots[dest[0]].shape[1]):
                dst = slots[dest[0]][:, group, dest[1], dest[3]:dest[4]]
                src = slots[left[0]][:, group, left[1], left[3]:left[4]]
                if op == 'max8':
                    nisa.max8(dst=dst, src=src)
                else:
                    vals = slots[right[0]][:, group, right[1], right[3]:right[4]]
                    nisa.nc_find_index8(dst=dst, data=src, vals=vals)
        elif op == 'expand':
            src = _conv._view(slots, left)
            dst = _conv._view(slots, dest)
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif op == 'clamp01':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.maximum, operand0=0., op1=nl.minimum, operand1=1., engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


class _Work:
    def __init__(self, cx):
        self.cx = cx
        self.owned = []

    def own(self, tile):
        self.owned.append(tile)
        return tile

    def temp(self, rows, width, dtype=nl.float32):
        return self.own(self.cx.temp(rows, width, dtype))

    def keep(self, *results):
        """End all other scratch lifetimes, never releasing a borrowed operand."""
        for tile in self.owned:
            if tile not in results:
                self.cx.release(tile)
        self.owned = [tile for tile in self.owned if tile in results]

    def extra(self, op, dst, src, other=None):
        self.cx.ops.append((op, dst.ref(), src.ref(), None if other is None else other.ref()))
        self.cx.instructions['Vector'] += self.cx.G if op in ('max8', 'find8') else 1
        return dst

    def expand(self, src, shape):
        if src.shape == shape:
            return src
        return self.extra('expand', self.temp(*shape), src)

    def op(self, op, left, right=None):
        if isinstance(right, _conv.Tile):
            shape = tuple(map(max, zip(left.shape, right.shape, strict=True)))
            left, right = self.expand(left, shape), self.expand(right, shape)
        return self.own(self.cx.binary(op, left, right))

    def choose(self, mask, yes, no):
        if isinstance(no, _conv.Tile):
            no = self.expand(no, yes.shape)
        return self.own(self.cx.select(self.expand(mask, yes.shape), yes, no))

    def dot(self, first, second):
        product = self.op('mul', first, second)
        return self.op('add', self.op('add', product.rows(0, 1), product.rows(1, 1)), product.rows(2, 1))

    def cross(self, first, second):
        result = self.temp(3, max(first.shape[1], second.shape[1]))
        for axis in range(3):
            lo, hi = (axis + 1) % 3, (axis + 2) % 3
            pos = self.op('mul', first.rows(lo, 1), second.rows(hi, 1))
            neg = self.op('mul', first.rows(hi, 1), second.rows(lo, 1))
            self.cx.issue('sub', result.rows(axis, 1), pos, neg)
        return result

    def divisor(self, value):
        zero = self.op('le', self.op('abs', value), 0.)
        safe = self.choose(zero, self.op('fill', value, 1e-6), value)
        inverse = self.own(emit_recip(self.cx, safe))
        high = self.op('mask_bits', safe, 0xfffff000)
        return inverse, high, self.op('sub', safe, high)

    def divide(self, num, divisor):
        """Correct reciprocal multiplication before its rounding can break a geometric tie."""
        inverse, den_hi, den_lo = divisor
        quotient = self.op('mul', num, inverse)
        high = self.op('mask_bits', quotient, 0xfffff000)
        low = self.op('sub', quotient, high)
        residual = self.op('sub', num, self.op('mul', high, den_hi))
        for left, right in ((low, den_hi), (high, den_lo), (low, den_lo)):
            residual = self.op('sub', residual, self.op('mul', left, right))
        corrected = self.op('add', quotient, self.op('mul', residual, inverse))
        finite = self.op('lt', self.op('abs', quotient), float('inf'))
        return self.choose(finite, corrected, quotient)

    def sum(self, values):
        result = self.temp(values.shape[0], 1)
        self.cx.issue('sum_cols', result, values)
        return result

    def index(self, scores):
        width = scores.shape[1]
        if width < 8:
            padded = self.temp(1, 8)
            self.cx.issue('fill', padded, padded, -3.4e38)
            self.cx.issue('copy', padded.cols(0, width), scores)
            scores = padded
        values = self.extra('max8', self.temp(1, 8), scores)
        indices = self.extra('find8', self.temp(1, 8, nl.uint32), scores, values)
        return self.op('copy', indices.cols(0))

    def ramp(self, width):
        ramp = self.temp(1, width)
        for col in range(width):
            self.cx.issue('fill', ramp.cols(col), ramp.cols(col), float(col))
        return ramp

    def equal(self, first, second):
        return self.op('lt', self.op('abs', self.op('sub', first, second)), .5)

    def point(self, table, index, ramp):
        return self.sum(self.op('mul', table, self.equal(index, ramp)))


def emit_manifold_points(cx, poly, mask, normal):
    """Select four indices from [3,C] points, [1,C] mask and [3,1] normal."""
    work = _Work(cx)
    ramp = work.ramp(poly.shape[1])
    penalty = work.choose(mask, work.op('fill', mask, 0.), -1e6)
    first = work.index(penalty)
    anchor = work.point(poly, first, ramp)
    poly = work.choose(mask, poly, anchor)
    delta = work.op('sub', anchor, poly)
    second = work.index(work.op('add', work.dot(delta, delta), penalty))
    far = work.point(poly, second, ramp)
    work.keep(first, second, ramp, penalty, poly, delta, far, anchor)

    def width(base, tip, offsets):
        return work.op('abs', work.dot(offsets, work.cross(normal, work.op('sub', base, tip))))

    third = work.index(work.op('add', width(anchor, far, delta), penalty))
    apex = work.point(poly, third, ramp)
    work.keep(first, second, third, poly, delta, far, anchor, apex)
    sides = work.op('add', width(anchor, apex, delta), width(far, apex, work.op('sub', far, poly)))
    fourth = work.index(work.choose(mask, sides, -1e6))
    result = work.temp(1, 4, nl.int32)
    for col, index in enumerate((first, second, third, fourth)):
        cx.issue('copy', result.cols(col), index)
    work.keep(result)
    return result


def emit_clip_edge_to_planes(cx, p0, p1, plane_pts, plane_normals):
    """Clip one edge against every column; return [3,2] points and [1,1] validity."""
    work = _Work(cx)
    direction = work.op('sub', p1, p0)
    num = work.op('sub', work.dot(plane_pts, plane_normals), work.dot(p0, plane_normals))
    param = work.divide(num, work.divisor(work.dot(direction, plane_normals)))
    clipped = work.extra('clamp01', work.temp(*param.shape), param)
    hits = work.op('add', p0, work.op('mul', direction, clipped))
    ramp = work.ramp(plane_pts.shape[1])
    outside = [work.op('greater', work.dot(work.op('sub', pt, plane_pts), plane_normals),
                       work.op('fill', num, 1e-6)) for pt in (p0, p1)]
    valid = work.op('lt', work.sum(work.op('mul', *outside)), .5)
    result = work.temp(3, 2)
    for col, (origin, other) in enumerate(((p0, p1), (p1, p0))):
        work.keep(result, direction, hits, ramp, valid, *outside)
        candidates = work.choose(outside[col], hits, origin)
        score = work.dot(work.op('sub', candidates, origin), work.op('sub', other, origin))
        pt = work.point(candidates, work.index(score), ramp)
        cx.issue('copy', result.cols(col), work.choose(valid, pt, origin))
    ordered = work.op('ge', work.dot(work.op('sub', result.cols(1), result.cols(0)), direction), 0.)
    mask = work.temp(1, 1, nl.int32)
    cx.issue('mul', mask, valid, ordered)
    work.keep(result, mask)
    return result, mask


def _edges(work, poly, normal, mask):
    end = work.choose(mask, poly, 0.)
    width = poly.shape[1]
    start = work.temp(3, width)
    last = work.op('offset', work.sum(mask), -1.)
    work.cx.issue('copy', start.cols(0), work.point(end, last, work.ramp(width)))
    if width > 1:
        work.cx.issue('copy', start.cols(1, width-1), end.cols(0, width-1))
    planes = work.choose(mask, work.cross(work.op('sub', end, start), normal), 0.)
    return start, end, planes


def emit_clip(cx, clipping_poly, subject_poly, clipping_norm, subject_norm, clipping_mask=None, subject_mask=None):
    """Return incident-edge pairs then projected reference-edge pairs; do not compact."""
    work = _Work(cx)
    if clipping_mask is None:
        clipping_mask = work.op('fill', clipping_poly.rows(0, 1), 1.)
    if subject_mask is None:
        subject_mask = work.op('fill', subject_poly.rows(0, 1), 1.)
    ref0, ref1, ref_planes = _edges(work, clipping_poly, clipping_norm, clipping_mask)
    work.keep(ref0, ref1, ref_planes, clipping_mask, subject_mask)
    sub0, sub1, sub_planes = _edges(work, subject_poly, subject_norm, subject_mask)
    work.keep(ref0, ref1, ref_planes, sub0, sub1, sub_planes, clipping_mask, subject_mask)
    height = work.dot(sub1.cols(0), subject_norm)
    divisor = work.divisor(work.dot(clipping_norm, subject_norm))

    def project(points):
        param = work.divide(work.op('sub', height, work.dot(points, subject_norm)), divisor)
        return work.op('add', points, work.op('mul', param, clipping_norm))

    width = 2 * (ref0.shape[1] + sub0.shape[1])
    points, masks = work.temp(3, width), work.temp(1, width, nl.int32)
    offset = 0
    directions = (
        (sub0, sub1, subject_mask, ref0, ref_planes, clipping_mask),
        (project(ref0), project(ref1), clipping_mask, sub0, sub_planes, subject_mask),
    )
    work.keep(points, masks, *(tile for args in directions for tile in args))
    for start, end, mask, plane_pts, planes, active in directions:
        enabled = work.op('mul', mask, work.op('ge', work.sum(active), 1.))
        for edge in range(start.shape[1]):
            pair, valid = emit_clip_edge_to_planes(cx, start.cols(edge), end.cols(edge), plane_pts, planes)
            cx.issue('copy', points.cols(offset, 2), pair)
            cx.issue('mul', masks.cols(offset), valid, enabled.cols(edge))
            cx.issue('copy', masks.cols(offset+1), masks.cols(offset))
            offset += 2
            cx.release(pair)
            cx.release(valid)
    work.keep(points, masks)
    return points, masks


def emit_create_contact_manifold(cx, clipping_poly, subject_poly, clipping_norm, subject_norm, sep_axis,
                                 clipping_mask=None, subject_mask=None):
    """Return four signed distances, four reference-plane points and four normals."""
    work = _Work(cx)
    incident, mask = emit_clip(cx, clipping_poly, subject_poly, clipping_norm, subject_norm,
                              clipping_mask, subject_mask)
    work.own(incident)
    work.own(mask)
    delta = work.op('sub', incident, clipping_poly.cols(0))
    square = work.dot(clipping_norm, clipping_norm)
    zero = work.op('le', square, 0.)
    safe = work.choose(zero, work.op('fill', square, 1.), square)
    inverse = work.own(emit_rsqrt(cx, safe))
    unit = work.op('mul', clipping_norm, work.choose(zero, work.op('fill', square, 1e6), inverse))
    reference = work.op('sub', incident, work.op('mul', work.dot(delta, unit), unit))
    depth = work.dot(work.op('sub', incident, reference), clipping_norm)
    active = work.op('mul', mask, work.op('lt', work.dot(delta, clipping_norm), -1e-6))
    work.keep(active, depth, reference)
    indices = work.own(emit_manifold_points(cx, reference, active, clipping_norm))
    pos, dist = work.temp(3, 4), work.temp(1, 4)
    ramp = work.ramp(reference.shape[1])
    for slot in range(4):
        work.keep(indices, pos, dist, ramp, active, depth, reference)
        index = indices.cols(slot)
        cx.issue('copy', pos.cols(slot), work.point(reference, index, ramp))
        valid = work.point(active, index, ramp)
        for prev in range(slot):
            if PREVIOUS_OR_SELF[slot, prev]:
                valid = work.choose(work.equal(index, indices.cols(prev)), work.op('fill', valid, 0.), valid)
        cx.issue('copy', dist.cols(slot), work.choose(valid, work.point(depth, index, ramp), 1.))
    normal = work.expand(work.op('neg', sep_axis), (3, 4))
    work.keep(dist, pos, normal)
    return dist, pos, normal


def slot_bound(cx):
    """Include released slots of different shapes still declared by the standalone wrapper."""
    bound = cx.slot_bytes
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    return bound


def build(m=None, G=1, *, width=None, operation='create_contact_manifold'):
    if width is None:
        width = max(1, make_convex(m).padded.face.shape[-1]) if m is not None else 4
    if m is not None:
        return m.cache((__name__, G, width, operation), lambda: build(None, G, width=width, operation=operation))
    if width < 1:
        raise ValueError('expected nonempty face tiles')
    cx = _conv.Context(G)
    specs = dict(zip(BINDING.reads, ((3, width), (3, width), (3, 1), (3, 1), (3, 1), (1, width), (1, width)),
                     strict=True))
    reads, writes = BINDING.reads, BINDING.writes
    if operation == 'clip':
        reads, writes = reads[:4] + reads[5:], ('points', 'mask')
    elif operation == 'manifold_points':
        reads, writes = ('subject_poly', 'subject_mask', 'subject_norm'), ('indices',)
    elif operation == 'clip_edge_to_planes':
        reads, writes = ('p0', 'p1', 'plane_pts', 'plane_normals'), ('points', 'valid')
        specs.update(p0=(3, 1), p1=(3, 1), plane_pts=(3, width), plane_normals=(3, width))
    elif operation != 'create_contact_manifold':
        raise ValueError(operation)
    emitter = {'clip': emit_clip, 'manifold_points': emit_manifold_points,
               'clip_edge_to_planes': emit_clip_edge_to_planes, 'create_contact_manifold': emit_create_contact_manifold}
    try:
        inputs = [cx.temp(*specs[key], nl.int32 if key.endswith('_mask') else nl.float32) for key in reads]
        result = emitter[operation](cx, *inputs)
        bound = slot_bound(cx)
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'{operation}, nfv_max={width}, G={G}: {error}') from error
    outputs = tuple(tile.slot for tile in (result if isinstance(result, tuple) else (result,)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def probe(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None):
        args = (first, second, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        arrays = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            arrays.append(out)
        return tuple(arrays)

    return _conv.Kernel('_convex', reads, writes, G, cx.instructions, bound, probe, shapes[:count],
                        tuple(np.int32 if key.endswith('_mask') else np.float32 for key in reads))
