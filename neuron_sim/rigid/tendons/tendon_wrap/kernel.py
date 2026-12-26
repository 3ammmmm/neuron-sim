"""Single-obstacle contact geometry, emitted across a static group of triples."""

from math import pi

from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_mat_t_vec, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_acos, emit_atan2, emit_sincos


class _Plane:
    """Scratch scope for a batch of planar problems; operands are borrowed."""

    def __init__(self, cx):
        self.cx = cx
        self.scratch = []

    def own(self, tile):
        self.scratch.append(tile)
        return tile

    def finish(self, *results):
        for tile in self.scratch:
            if tile not in results:
                self.cx.release(tile)
        return results

    def op(self, name, left, right=None):
        return self.own(self.cx.binary(name, left, right))

    def choose(self, mask, yes, no):
        return self.own(self.cx.select(mask, yes, no))

    def add(self, left, right):
        return self.op('add', left, right)

    def sub(self, left, right):
        return self.op('sub', left, right)

    def mul(self, left, right):
        return self.op('mul', left, right)

    def gt(self, left, right):
        return self.op('greater', left, right)

    def invert(self, mask):
        return self.op('le', mask, 0.)

    def either(self, left, right):
        return self.op('ge', self.add(left, right), 1.)

    def floor(self, value, limit):
        return self.choose(self.op('ge', value, limit), value, limit)

    def inv(self, safe):
        return self.own(emit_recip(self.cx, safe))

    def root(self, value):
        positive = self.op('ge', value, 2.**-149)
        safe = self.choose(positive, value, 1.)
        inverse = self.own(emit_rsqrt(self.cx, safe))
        return self.choose(positive, self.mul(safe, inverse), 0.)

    def dot(self, first, second):
        products = [self.mul(left, right) for left, right in zip(first, second, strict=True)]
        result = products[0]
        for product in products[1:]:
            result = self.add(result, product)
        return result

    def cross(self, first, second):
        return self.sub(self.mul(first[0], second[1]), self.mul(first[1], second[0]))

    def angle(self, first, second):
        return self.own(emit_atan2(self.cx, self.cross(first, second), self.dot(first, second)))

    def asin(self, value):
        upper = self.choose(self.op('le', value, 1.), value, 1.)
        clamped = self.floor(upper, -1.)
        root = self.root(self.mul(self.op('offset', clamped, 1.), self.op('offset', self.op('neg', clamped), 1.)))
        return self.own(emit_atan2(self.cx, clamped, root))

    def sincos(self, angle):
        return tuple(self.own(tile) for tile in emit_sincos(self.cx, angle))

    def stack(self, components):
        result = self.own(self.cx.temp(components[0].shape[0], len(components)))
        for index, component in enumerate(components):
            self.cx.issue('copy', result.cols(index), component)
        return result

    def diff(self, first, second):
        return tuple(self.sub(left, right) for left, right in zip(first, second, strict=True))

    def unit(self, vector):
        length = self.root(self.dot(vector, vector))
        good = self.op('ge', length, 1e-15)
        inverse = self.inv(self.choose(good, length, 1.))
        return tuple(self.choose(good, self.mul(value, inverse), float(i == 0)) for i, value in enumerate(vector))


def _intersects(work, first, near, second, far):
    ray = work.diff(near, first)
    other = work.diff(far, second)
    determinant = work.cross(ray, other)
    sign = work.choose(work.gt(determinant, work.op('fill', determinant, 0.)), work.op('fill', determinant, 1.), -1.)
    mask = work.op('ge', work.op('abs', determinant), 1e-15)
    for offset, comparison in ((work.diff(first, second), 'ge'), (work.diff(near, far), 'lt')):
        for direction in (other, ray):
            mask = work.mul(mask, work.op(comparison, work.mul(sign, work.cross(direction, offset)), 0.))
    return mask


def _circle(cx, first, second, side, radius, has_side):
    """Score both tangent pairs, or choose their winding with a sidesite."""
    work = _Plane(cx)
    square = work.mul(radius, radius)
    delta = work.diff(second, first)
    span = work.dot(delta, delta)
    fraction = work.mul(work.op('neg', work.dot(first, delta)), work.inv(work.floor(span, 1e-15)))
    clipped = work.choose(work.op('le', fraction, 1.), work.floor(fraction, 0.), 1.)
    nearest = tuple(work.add(base, work.mul(clipped, change)) for base, change in zip(first, delta, strict=True))
    winding = work.add(work.angle(first, side), work.angle(side, second)) if has_side else None
    straight = work.gt(work.dot(nearest, nearest), square)
    if has_side:
        straight = work.mul(straight, work.op('lt', work.op('abs', work.sub(winding, work.angle(first, second))), pi))
    invalid = work.either(straight, work.either(work.op('lt', span, 1e-15), work.op('lt', radius, 1e-15)))
    candidates = [[], []]
    for index, point in enumerate((first, second)):
        squared = work.dot(point, point)
        invalid = work.either(invalid, work.gt(square, squared))
        inverse = work.op('recip_exact', work.floor(squared, 1e-15))
        arm = work.mul(radius, work.root(work.sub(squared, square)))
        perp = (point[1], work.op('neg', point[0])) if not index else (work.op('neg', point[1]), point[0])
        for candidate, combine in zip(candidates, (work.add, work.sub), strict=True):
            candidate.append(tuple(work.mul(inverse, combine(work.mul(square, val), work.mul(arm, rot)))
                                   for val, rot in zip(point, perp, strict=True)))
    if has_side:
        choice = work.gt(winding, work.op('fill', winding, 0.))
    else:
        scores = []
        for near, far in candidates:
            diff = work.diff(near, far)
            scores.append(work.choose(work.invert(_intersects(work, first, near, second, far)),
                                      work.op('neg', work.dot(diff, diff)), -10000.))
        choice = work.invert(work.gt(*scores))
    near, far = [tuple(work.choose(choice, neg, pos) for pos, neg in zip(*pair, strict=True))
                 for pair in zip(*candidates, strict=True)]
    if has_side:
        angle = work.op('abs', work.sub(work.sub(winding, work.angle(first, near)), work.angle(far, second)))
    else:
        cross = work.op('neg', work.cross(near, far))
        angle = work.own(emit_atan2(cx, work.op('abs', cross), work.dot(near, far)))
        long = work.choose(choice, work.gt(cross, work.op('fill', cross, 0.)), work.op('lt', cross, 0.))
        long = work.mul(long, work.gt(angle, work.op('fill', angle, 1e-6)))
        angle = work.choose(long, work.op('offset', work.op('neg', angle), 2*pi), angle)
    valid = work.invert(work.either(invalid, _intersects(work, first, near, second, far)))
    return work.finish(work.choose(valid, work.mul(radius, angle), -1.), *near, *far)


def _inside(cx, first, second, radius):
    """Five masked Newton updates in the contact-angle variable."""
    work = _Plane(cx)
    lengths = [work.root(work.dot(point, point)) for point in (first, second)]
    delta = work.diff(second, first)
    squared = work.dot(delta, delta)
    fraction = work.mul(work.op('neg', work.dot(first, delta)), work.inv(work.floor(squared, 1e-15)))
    nearest = tuple(work.add(base, work.mul(fraction, change)) for base, change in zip(first, delta, strict=True))
    between = work.mul(work.gt(fraction, work.op('fill', fraction, 0.)), work.op('lt', fraction, 1.))
    between = work.mul(between, work.gt(squared, work.op('fill', squared, 1e-15)))
    invalid = work.mul(between, work.invert(work.gt(work.root(work.dot(nearest, nearest)), radius)))
    invalid = work.either(invalid, work.op('lt', radius, 1e-15))
    ratios = []
    for length in lengths:
        invalid = work.either(invalid, work.invert(work.gt(length, radius)))
        ratio = work.mul(radius, work.inv(work.floor(length, 1e-15)))
        ratios.append(work.choose(work.op('le', ratio, 1.), work.floor(ratio, 0.), 1.))
    cosine = work.mul(work.sub(work.dot(lengths, lengths), squared),
                      work.inv(work.floor(work.op('scale', work.mul(*lengths), 2.), 1e-15)))
    invalid = work.either(invalid, work.op('lt', cosine, -1.))
    angle = work.own(emit_acos(cx, cosine))
    phi = work.op('fill', angle, pi/2)
    value = work.add(work.op('offset', work.add(*(work.asin(ratio) for ratio in ratios)), -pi), angle)
    fallback = work.either(work.gt(cosine, work.op('fill', cosine, 1.)), work.gt(value, work.op('fill', value, 0.)))
    active = work.invert(work.either(work.either(invalid, fallback), work.op('le', work.op('abs', value), 1e-6)))
    for _ in range(5):
        step = _Plane(cx)
        sine, cos = step.sincos(phi)
        terms = []
        for ratio in ratios:
            radicand = step.mul(step.mul(step.mul(sine, sine), ratio), ratio)
            root = step.root(step.op('offset', step.op('neg', radicand), 1.))
            terms.append(step.mul(ratio, step.inv(step.floor(root, 1e-15))))
        derivative = step.op('offset', step.mul(cos, step.add(*terms)), -2.)
        safe = step.choose(step.op('lt', derivative, -1e-15), derivative, -1.)
        trial = step.sub(phi, step.mul(value, step.inv(safe)))
        failed = step.either(step.gt(derivative, step.op('fill', derivative, -1e-15)), step.gt(trial, phi))
        phi = step.choose(step.mul(active, step.invert(failed)), trial, phi)
        sine, _cos = step.sincos(phi)
        value = step.add(step.sub(step.add(*(step.asin(step.mul(ratio, sine)) for ratio in ratios)),
                                  step.op('scale', phi, 2.)), angle)
        failed = step.either(failed, step.gt(value, step.op('fill', value, 1e-6)))
        fallback = step.either(fallback, step.mul(active, failed))
        active = step.mul(active, step.invert(step.either(failed, step.op('le', step.op('abs', value), 1e-6))))
        work.scratch.extend(step.finish(phi, value, fallback, active))
    fallback = work.either(fallback, active)
    positive = work.gt(work.cross(first, second), work.op('fill', radius, 0.))
    base = work.unit(tuple(work.choose(positive, left, right) for left, right in zip(first, second, strict=True)))
    sine, _cos = work.sincos(phi)
    rotation = work.sub(phi, work.asin(work.mul(work.choose(positive, *ratios), sine)))
    sine, cos = work.sincos(rotation)
    point = (work.sub(work.mul(cos, base[0]), work.mul(sine, base[1])),
             work.add(work.mul(sine, base[0]), work.mul(cos, base[1])))
    average = work.unit(tuple(work.op('scale', work.add(left, right), .5) for left, right in
                              zip(first, second, strict=True)))
    return work.finish(work.op('neg', invalid), *(work.mul(radius, work.choose(fallback, avg, val))
                                                for avg, val in zip(average, point, strict=True)))


def emit(cx, first, second, center, matrix, side, radii, sphere):
    """Borrow world-space inputs; return arc (-1 if clear) and both world contacts."""
    work = _Plane(cx)
    radius = work.own(cx.temp(len(radii), 1))
    for row, value in enumerate(radii):
        dst = radius.rows(row, 1)
        cx.issue('fill', dst, dst, float(value))
    local = [work.own(emit_mat_t_vec(cx, matrix, work.sub(point, center)))
             for point in (first, second, side) if point is not None]

    def components(vector):
        return tuple(vector.cols(index) for index in range(3))

    if sphere:
        def normalized(vector):
            unit, norm = emit_normalize3(cx, vector)
            cx.release(norm)
            return work.own(unit)

        axis = normalized(local[0])
        normal = work.own(emit_cross(cx, *local[:2]))
        absolute = [work.op('abs', val) for val in components(axis)]
        largest = [work.mul(work.gt(absolute[i], absolute[(i+1)%3]), work.gt(absolute[i], absolute[(i+2)%3]))
                   for i in (1, 2)]
        alternate = work.stack((work.either(*largest), *(work.invert(val) for val in largest)))
        backup = work.own(emit_cross(cx, axis, alternate))
        tiny = work.op('lt', work.root(work.dot(components(normal), components(normal))), 1e-15)
        for col in range(3):
            cx.issue('copy_if', normal.cols(col), backup.cols(col), tiny)
        basis = (components(axis), components(normalized(work.own(emit_cross(cx, normalized(normal), axis)))))
        planar = [tuple(work.dot(components(vec), direction) for direction in basis) for vec in local]
    else:
        planar = [components(vec)[:2] for vec in local]
    projected = tuple(work.mul(radius, val) for val in work.unit(planar[2])) if side is not None else None
    arc, *contacts = (work.own(tile) for tile in _circle(cx, *planar[:2], projected, radius, side is not None))
    if side is not None:
        inner, *point = (work.own(tile) for tile in _inside(cx, *planar[:2], radius))
        inside = work.gt(radius, work.root(work.dot(components(local[2]), components(local[2]))))
        arc = work.choose(inside, inner, arc)
        contacts = [work.choose(inside, val, ext) for val, ext in zip(point * 2, contacts, strict=True)]
    valid = work.op('ge', arc, 0.)
    for vec in local[:2]:
        valid = work.mul(valid, work.op('ge', work.root(work.dot(components(vec), components(vec))), 1e-15))
    points = (contacts[:2], contacts[2:])
    if sphere:
        columns = tuple(zip(*basis, strict=True))
        vectors = [work.stack(tuple(work.dot(point, column) for column in columns)) for point in points]
    else:
        differences = [work.diff(pt, contact) for pt, contact in zip(planar[:2], points, strict=True)]
        near, far = (work.root(work.dot(diff, diff)) for diff in differences)
        partial = work.add(near, arc)
        total = work.add(partial, far)
        safe = work.choose(work.mul(valid, work.gt(total, work.op('fill', total, 0.))), total, 1.)
        inverse = work.inv(safe)
        height = work.sub(local[1].cols(2), local[0].cols(2))
        heights = [work.add(local[0].cols(2), work.mul(work.mul(height, dist), inverse)) for dist in (near, partial)]
        arc_delta = (arc, work.sub(heights[1], heights[0]))
        arc = work.root(work.dot(arc_delta, arc_delta))
        vectors = [work.stack((*point, axial)) for point, axial in zip(points, heights, strict=True)]
    world = [work.add(work.own(emit_mat_vec(cx, matrix, vec)), center) for vec in vectors]
    for vec in world:
        for col in range(3):
            cx.issue('copy', vec.cols(col), work.choose(valid, vec.cols(col), 0.))
    return work.finish(work.choose(valid, arc, -1.), *world)
