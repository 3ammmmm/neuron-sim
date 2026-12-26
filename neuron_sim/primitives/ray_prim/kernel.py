"""Inline local ray intersections. XYZ rows, one same-family geometry per column."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import RAY_MISS_T
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.ray_prim.static import BOX_AXIS, BOX_IFACE, BOX_SIDE, MINVAL
from neuron_sim.types import Binding, GeomType

BINDING = Binding("_ray_prim", ("ray_pnt", "ray_vec"), ("ray_dist",))


class _Work:
    """Own intermediates for one fixed candidate; never release caller's views."""

    def __init__(self, cx):
        self.cx = cx
        self.temps = []

    def keep(self, tile):
        self.temps.append(tile)
        return tile

    def finish(self, *outputs):
        for tile in self.temps:
            if tile not in outputs:
                self.cx.release(tile)
        self.temps.clear()

    def op(self, name, left, right=None):
        return self.keep(self.cx.binary(name, left, right))

    def select(self, mask, yes, no):
        return self.keep(self.cx.select(mask, yes, no))

    def recip(self, value):
        return self.keep(emit_recip(self.cx, value))

    def dot(self, left, right):
        products = [self.op("mul", lhs, rhs) for lhs, rhs in zip(left, right, strict=True)]
        total = products[0]
        for product in products[1:]:
            self.cx.issue("add", total, total, product)
        return total

    def candidate(self, distance, valid):
        valid = self.op("mul", valid, self.op("ge", distance, 0.))
        valid = self.op("mul", valid, self.op("le", distance, float(RAY_MISS_T)))
        return valid, distance

    def nearest(self, first, second):
        choose = self.select(first[0], self.op("greater", first[1], second[1]), 1.)
        choose = self.op("mul", choose, second[0])
        return self.select(choose, second[0], first[0]), self.select(choose, second[1], first[1])

    def merge(self, best, candidate):
        for dst, src in zip(best, self.nearest(best, candidate), strict=True):
            self.cx.issue("copy", dst, src)

    def empty(self, like):
        return self.op("fill", like, 0.), self.op("fill", like, float(RAY_MISS_T))

    def at(self, point, direction, dist):
        return self.op("add", point, self.op("mul", direction, dist))

    def inside(self, point, limit):
        return self.op("le", self.op("greater", self.op("abs", point), limit), 0.)


def _roots(cx, quad, half_linear, constant, *, stable_exit=False):
    """For a positive quadratic, c > 0 and b >= 0 excludes both forward roots."""
    work = _Work(cx)
    det = work.op("sub", work.op("mul", half_linear, half_linear), work.op("mul", quad, constant))
    valid = work.op("mul", work.op("ge", det, 0.), work.op("ge", quad, MINVAL))
    valid = work.select(work.op("lt", half_linear, 0.), valid, work.op("mul", valid, work.op("le", constant, 0.)))
    positive = work.op("greater", det, work.op("fill", det, 0.))
    safe = work.select(positive, det, 1.)
    inv_radical = work.keep(emit_rsqrt(cx, safe, seed=_exact_rsqrt_seed, steps=0))
    radical = work.keep(emit_recip(cx, inv_radical, seed=_exact_seed, steps=0))
    surface = work.op("le", work.op("abs", constant), 0.)
    radical = work.select(positive, work.select(surface, work.op("abs", half_linear), radical), 0.)
    inverse = work.recip(work.select(valid, quad, 1.))
    center = work.op("neg", half_linear)
    roots = []
    for sign in ("sub", "add"):
        numerator = work.op(sign, center, radical)
        scale = inverse
        if stable_exit and sign == "add":
            outward = work.op("mul", work.op("ge", half_linear, 0.), work.op("lt", constant, 0.))
            use_conjugate = work.op("mul", outward, positive)
            denominator = work.select(use_conjugate, work.op("add", half_linear, radical), 1.)
            numerator = work.select(use_conjugate, work.op("neg", constant), numerator)
            scale = work.select(use_conjugate, work.recip(denominator), inverse)
        distance = work.op("mul", numerator, scale)
        nonnegative = work.op("mul", valid, work.op("ge", numerator, 0.))
        roots.append((work.op("mul", nonnegative, work.op("le", distance, float(RAY_MISS_T))), distance))
    work.finish(*roots[0], *roots[1])
    return tuple(roots)


def _quadratic(work, quad, linear, constant, *, stable_exit=False):
    roots = _roots(work.cx, quad, linear, constant, stable_exit=stable_exit)
    return work.nearest(*(tuple(work.keep(tile) for tile in root) for root in roots))


def _inputs(work, pnt, vec, sizes, nsize):
    if pnt.shape != vec.shape or pnt.shape != (3, len(sizes)) or np.shape(sizes) != (len(sizes), 3):
        raise ValueError("expected XYZ tiles and one static size triple per column")
    axes = tuple(work.keep(work.cx.temp(1, len(sizes))) for _ in range(nsize))
    for axis, tile in enumerate(axes):
        for col, size in enumerate(sizes):
            part = tile.cols(col)
            work.cx.issue("fill", part, part, float(size[axis]))
    return tuple(pnt.rows(axis, 1) for axis in range(3)), tuple(vec.rows(axis, 1) for axis in range(3)), axes


def emit_ray_plane_hit(cx, pnt, vec, sizes):
    work = _Work(cx)
    point, direction, size = _inputs(work, pnt, vec, sizes, 2)
    valid = work.op("le", direction[2], -MINVAL)
    denominator = work.select(valid, direction[2], 1.)
    inverse = work.keep(emit_recip(cx, denominator, seed=_exact_seed, steps=0))
    dist = work.op("mul", work.op("neg", point[2]), inverse)
    for axis in range(2):
        inside = work.inside(work.at(point[axis], direction[axis], dist), size[axis])
        valid = work.op("mul", valid, work.select(work.op("le", size[axis], 0.), work.op("fill", inside, 1.), inside))
    result = work.candidate(dist, valid)
    work.finish(*result)
    return result


def _bound(work, point, direction, radius2):
    return _quadratic(work, work.dot(direction, direction), work.dot(point, direction),
                      work.op("sub", work.dot(point, point), radius2))


def emit_ray_sphere_hit(cx, pnt, vec, sizes):
    work = _Work(cx)
    point, direction, (radius,) = _inputs(work, pnt, vec, sizes, 1)
    constant = work.op("sub", work.dot(point, point), work.op("mul", radius, radius))
    result = _quadratic(work, work.dot(direction, direction), work.dot(point, direction), constant, stable_exit=True)
    work.finish(*result)
    return result


def _exact_seed(cx, value):
    """Avoid LUT rounding at extreme plane distances and near-tangent ellipsoids."""
    return cx.binary("recip_exact", value)


def _exact_rsqrt_seed(cx, value):
    return cx.binary("rsqrt_exact", value)


def emit_ray_ellipsoid_hit(cx, pnt, vec, sizes):
    work = _Work(cx)
    point, direction, size = _inputs(work, pnt, vec, sizes, 3)
    weights = tuple(work.keep(emit_recip(cx, work.op("mul", limit, limit), seed=_exact_seed, steps=0))
                    for limit in size)
    scaled = tuple(work.op("mul", weight, component) for weight, component in zip(weights, direction, strict=True))
    origins = tuple(work.op("mul", weight, component) for weight, component in zip(weights, point, strict=True))
    result = _quadratic(work, work.dot(scaled, direction), work.dot(scaled, point),
                        work.op("offset", work.dot(origins, point), -1.))
    work.finish(*result)
    return result


def _masked_root(work, root, valid):
    return work.op("mul", valid, root[0]), root[1]


def _height(work, point, direction, root):
    safe = work.select(root[0], root[1], 0.)
    return work.at(point[2], direction[2], safe)


def emit_ray_capsule_hit(cx, pnt, vec, sizes):
    work = _Work(cx)
    point, direction, (radius, half) = _inputs(work, pnt, vec, sizes, 2)
    radius2 = work.op("mul", radius, radius)
    side = _bound(work, point[:2], direction[:2], radius2)
    best = _masked_root(work, side, work.inside(_height(work, point, direction, side), half))
    quad = work.dot(direction, direction)
    for sign in (1., -1.):
        cap = _Work(cx)
        delta = (*point[:2], cap.op("sub", point[2], cap.op("scale", half, sign)))
        roots = _roots(cx, quad, cap.dot(direction, delta), cap.op("sub", cap.dot(delta, delta), radius2))
        for root in roots:
            for tile in root:
                cap.keep(tile)
            height = cap.op("scale", _height(cap, point, direction, root), sign)
            hit = _masked_root(cap, root, cap.op("le", cap.op("greater", half, height), 0.))
            cap.merge(best, hit)
        cap.finish()
    extent = work.op("add", radius, half)
    bound = _bound(work, point, direction, work.op("mul", extent, extent))
    result = _masked_root(work, best, bound[0])
    work.finish(*result)
    return result


def emit_ray_box_hit(cx, pnt, vec, sizes):
    work = _Work(cx)
    point, direction, size = _inputs(work, pnt, vec, sizes, 3)
    bound = _bound(work, point, direction, work.dot(size, size))
    best = work.empty(bound[0])
    for axis, others, sign in zip(BOX_AXIS, BOX_IFACE, BOX_SIDE, strict=True):
        face = _Work(cx)
        valid = face.op("lt", face.op("scale", face.op("abs", direction[axis]), -1.), -MINVAL)
        delta = face.op("sub", face.op("scale", size[axis], float(sign)), point[axis])
        dist = face.op("mul", delta, face.recip(face.select(valid, direction[axis], 1.)))
        for other in others:
            inside = face.inside(face.at(point[other], direction[other], dist), size[other])
            valid = face.op("mul", valid, inside)
        face.merge(best, face.candidate(dist, valid))
        face.finish()
    result = _masked_root(work, best, bound[0])
    work.finish(*result)
    return result


def _distance_only(emit):
    def distance(cx, pnt, vec, sizes):
        hit, value = emit(cx, pnt, vec, sizes)
        result = cx.select(hit, value, float(RAY_MISS_T))
        cx.release(hit)
        cx.release(value)
        return result

    return distance


emit_ray_plane = _distance_only(emit_ray_plane_hit)
emit_ray_sphere = _distance_only(emit_ray_sphere_hit)
emit_ray_capsule = _distance_only(emit_ray_capsule_hit)
emit_ray_ellipsoid = _distance_only(emit_ray_ellipsoid_hit)
emit_ray_box = _distance_only(emit_ray_box_hit)


_FAMILIES = ((GeomType.PLANE, emit_ray_plane), (GeomType.SPHERE, emit_ray_sphere),
             (GeomType.CAPSULE, emit_ray_capsule), (GeomType.ELLIPSOID, emit_ray_ellipsoid),
             (GeomType.BOX, emit_ray_box))


def build(m, G=1):
    """Verification wrapper. Pack columns in family order, then ascending geom id."""
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    groups = [(emit, np.flatnonzero(model.geom_type == kind)) for kind, emit in _FAMILIES]
    width = sum(len(ids) for _, ids in groups)
    if not width:
        raise ValueError("wrapper requires at least one analytic geometry")
    pnt, vec, dist = cx.temp(3, width), cx.temp(3, width), cx.temp(1, width)
    start = 0
    for emit, ids in groups:
        if len(ids):
            result = emit(cx, pnt.cols(start, len(ids)), vec.cols(start, len(ids)), model.geom_size[ids])
            cx.issue("copy", dist.cols(start, len(ids)), result)
            cx.release(result)
            start += len(ids)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += 3

    @nki.jit
    def kernel(ray_pnt, ray_vec):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=ray_pnt)
        nisa.dma_copy(dst=slots[1], src=ray_vec)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[2], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[2])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group,
                        cx.instructions, cx.peak, kernel, shapes[:2])
