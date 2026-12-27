"""Static capsule contacts; environments occupy P and pairs occupy free rows."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.convex_ccd.narrowphase_box_box.kernel import _Work as _VectorWork
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex.static import BINDING, EDGE_TOL, tables


class _Work(_VectorWork):
    def constant(self, rows):
        result = self.temp(len(rows), len(rows[0]))
        for index, row in enumerate(rows):
            for col, value in enumerate(row):
                target = result.rows(index, 1).cols(col)
                self.cx.issue('fill', target, target, float(value))
        return result

    def fill(self, ref, value):
        return self.op('fill', ref, float(value))

    def add(self, left, right):
        return self.op('add', left, right)

    def sub(self, left, right):
        return self.op('sub', left, right)

    def mul(self, left, right):
        return self.op('mul', left, right)

    def neg(self, value):
        return self.op('neg', value)

    def abs(self, value):
        return self.op('abs', value)

    def gt(self, left, right):
        return self.op('greater', left, right)

    def minimum(self, left, right):
        return self.choose(self.gt(left, right), right, left)

    def recip(self, value):
        return self.own(emit_recip(self.cx, value))

    def normalize(self, value):
        return tuple(self.own(out) for out in emit_normalize3(self.cx, value))

    def cross3(self, left, right):
        return self.own(_math.emit_cross(self.cx, left, right))


def _exit(work, center, axis, length, box, bases):
    parent = work
    work = _Work(parent.cx)
    best = work.fill(length, float('inf'))
    outward = bases[0]
    for index in range(6):
        direction = bases[index % 3]
        if index >= 3:
            direction, norm = work.normalize(work.cross3(direction, axis))
        projection = work.dot(direction, center)
        depth = work.sub(work.add(work.dot(work.abs(direction), box),
                                  work.mul(length, work.abs(work.dot(direction, axis)))), work.abs(projection))
        wins = work.gt(best, depth)
        if index >= 3:
            wins = work.mul(wins, work.op('ge', norm, 1e-15))
        outward = work.choose(wins, work.choose(work.op('lt', projection, 0.), work.neg(direction), direction), outward)
        best = work.choose(wins, depth, best)
        work.keep(outward, best)
    parent.owned.extend(work.owned)
    return best, outward


def _feature(work, center, half, length, box, bases):
    parent = work
    work = _Work(parent.cx)
    one = work.fill(length, 1.)
    best, param = work.fill(one, float('inf')), work.fill(one, 0.)
    face, edge, edge_t, kind = work.neg(one), param, param, work.neg(one)
    corner = work.fill(box, 0.)
    for end in (-1., 1.):
        point = work.add(center, work.op('scale', half, end))
        outside = work.gt(work.abs(point), box)
        delta = work.sub(point, work.clip(point, box))
        square = work.dot(delta, delta)
        wins = work.mul(work.op('le', work.sum(outside), 1.), work.gt(best, square))
        index = work.choose(outside.cols(0), work.fill(one, 0.),
                            work.choose(outside.cols(1), one, work.choose(outside.cols(2), work.fill(one, 2.), -1.)))
        best, param, face = (work.choose(wins, new, old) for new, old in
                             ((square, best), (work.fill(one, end), param), (index, face)))
    work.keep(one, best, param, face, edge, edge_t, kind, corner)
    bb = work.mul(length, length)
    for dim in range(3):
        width = box.cols(dim)
        aa, ab = work.mul(width, width), work.neg(work.mul(width, half.cols(dim)))
        det = work.sub(work.mul(aa, bb), work.mul(ab, ab))
        usable = work.op('ge', work.abs(det), 1e-15)
        inv = work.recip(work.choose(usable, det, 1.))
        inv_bb, inv_aa = work.recip(bb), work.recip(aa)
        for bits in range(8):
            if bits & (1 << dim):
                continue
            signs = [bool(bits & (1 << index)) for index in range(3)]
            origin = work.join(*(work.op('scale', box.cols(index), 0. if index == dim else (1. if sign else -1.))
                                 for index, sign in enumerate(signs)))
            delta = work.sub(origin, center)
            along_edge, along_cap = work.neg(work.mul(width, delta.cols(dim))), work.dot(half, delta)
            initial = work.mul(work.sub(work.mul(bb, along_edge), work.mul(ab, along_cap)), inv)
            raw_cap = work.mul(work.sub(work.mul(aa, along_cap), work.mul(ab, along_edge)), inv)
            raw_cap = work.choose(work.gt(work.abs(initial), one),
                                  work.mul(work.sub(along_cap, work.mul(ab, work.clip(initial, one))), inv_bb), raw_cap)
            cap_t = work.clip(raw_cap, one)
            raw_edge = work.choose(work.gt(work.abs(raw_cap), one),
                                   work.mul(work.sub(along_edge, work.mul(ab, cap_t)), inv_aa), initial)
            bounded = work.clip(raw_edge, one)
            delta = work.add(work.sub(delta, work.mul(half, cap_t)), work.mul(bases[dim], work.mul(width, bounded)))
            square = work.dot(delta, delta)
            work.keep(best, param, edge_t, edge, kind, corner, face, bb, one, aa, ab, usable, inv, inv_bb, inv_aa,
                      square, initial, raw_edge, cap_t, bounded)
            wins = work.mul(usable, work.gt(work.op('offset', best, -1e-15), square))
            side = work.choose(work.gt(initial, one), work.fill(one, 2.), work.choose(work.op('lt', initial, -1.),
                                                                                     work.fill(one, 0.), one))
            side = work.choose(work.gt(raw_edge, one), work.fill(one, 2.), work.choose(work.op('lt', raw_edge, -1.),
                                                                                      work.fill(one, 0.), side))
            corner_bits = work.join(*(work.op('ge', side, 2.) if index == dim else work.fill(one, sign)
                                      for index, sign in enumerate(signs)))
            best, param, edge_t, edge, kind, corner = (work.choose(wins, new, old) for new, old in (
                (square, best), (cap_t, param), (bounded, edge_t), (work.fill(one, dim), edge),
                (side, kind), (corner_bits, corner)))
            work.keep(best, param, edge_t, edge, kind, corner, face, bb, one, aa, ab, usable, inv, inv_bb, inv_aa)
    results = (param, face, edge, edge_t, kind, corner)
    work.keep(*results)
    parent.owned.extend(work.owned)
    return results


def _second(work, center, axis, half, box, param, face, edge, edge_t, kind, corner):
    parent = work
    work = _Work(parent.cx)
    one = work.fill(param, 1.)
    sign = work.gt(half, work.fill(half, 0.))
    relative = work.abs(work.sub(sign, corner))
    nonzero = work.gt(work.abs(half), work.fill(half, 0.))
    inv = work.recip(work.choose(nonzero, half, 1.))
    start = work.add(center, work.mul(param, half))
    limit = work.fill(param, 2.)
    sides = (box, work.neg(box))
    for side in sides:
        bounds = work.mul(work.mul(work.sub(side, start), inv), work.neg(param))
        for dim in range(3):
            value = bounds.cols(dim)
            other_dim = work.sub(one, work.equal(face, work.fill(one, dim)))
            active = work.mul(nonzero.cols(dim), work.mul(work.gt(value, work.fill(one, 0.)), other_dim))
            limit = work.minimum(limit, work.choose(active, value, 2.))
        work.keep(one, sign, relative, nonzero, inv, start, limit, sides[1])
    face_step = work.mul(work.neg(param), limit)
    work.keep(one, sign, relative, nonzero, inv, face_step)
    span = work.choose(nonzero, work.mul(work.op('scale', box, 2.), work.abs(inv)), float('inf'))
    count = work.sum(relative)
    single = work.equal(count, one)
    mask = work.choose(single, relative, work.sub(work.fill(relative, 1.), relative))
    dim = work.choose(mask.cols(0), work.fill(one, 0.), work.choose(mask.cols(1), one, 2.))
    component = work.coord(dim, axis)
    along = work.gt(work.mul(component, component), work.fill(one, .5))
    direction = work.choose(work.equal(single, along), one, -1.)
    limit = work.choose(along, work.coord(dim, span), work.minimum(work.coord(dim, span, 1), work.coord(dim, span, 2)))
    corner_step = work.mul(direction, work.minimum(work.sub(one, work.mul(direction, param)), limit))
    work.keep(one, sign, relative, nonzero, inv, face_step, span, count, corner_step)
    left = work.gt(work.abs(work.coord(edge, axis, 1)), work.abs(work.coord(edge, axis, 2)))
    positive = work.choose(left, work.coord(edge, relative, 1), work.coord(edge, relative, 2))
    direction = work.choose(positive, one, -1.)
    remaining = work.choose(work.equal(work.coord(edge, sign), positive), work.sub(one, edge_t), work.add(one, edge_t))
    limit = work.mul(work.mul(work.coord(edge, box), remaining), work.abs(work.coord(edge, inv)))
    limit = work.choose(work.coord(edge, nonzero), limit, float('inf'))
    step = work.minimum(work.sub(one, work.mul(direction, param)),
                        work.choose(left, work.coord(edge, span, 1), work.coord(edge, span, 2)))
    edge_step = work.mul(direction, work.choose(work.gt(step, limit), limit, step))
    work.keep(one, relative, face_step, count, corner_step, edge_step)
    is_face, is_edge = work.op('lt', kind, 0.), work.equal(kind, one)
    crossing = work.equal(work.sub(count, work.coord(edge, relative)), one)
    generate = work.choose(is_face, work.op('ge', face, 0.), work.choose(is_edge, crossing,
                           work.mul(work.op('ge', count, 1.), work.op('lt', count, 3.))))
    step = work.choose(is_face, face_step, work.choose(is_edge, edge_step, corner_step))
    second = work.choose(generate, step, 0.)
    work.keep(second, generate)
    parent.owned.extend(work.owned)
    return second, generate


def _box(work, center, axis, radius, length, box, margin):
    parent = work
    work = _Work(parent.cx)
    bases = [work.join(*(work.fill(length, dim == index) for dim in range(3))) for index in range(3)]
    work.keep(*bases)
    depth, outward = _exit(work, center, axis, length, box, bases)
    shift = work.choose(work.gt(depth, work.fill(depth, 0.)), work.add(depth, radius), 0.)
    offset = work.mul(shift, outward)
    center, half = work.add(center, offset), work.mul(axis, length)
    feature = _feature(work, center, half, length, box, bases)
    second, generated = _second(work, center, axis, half, box, *feature)
    results = []
    for slot, param in enumerate((feature[0], work.add(feature[0], second))):
        outer, work = work, _Work(work.cx)
        point = work.add(center, work.mul(param, half))
        delta = work.sub(work.clip(point, box), point)
        normal, distance = work.normalize(delta)
        closest, nearest = work.fill(distance, float('inf')), bases[0]
        for dim in range(3):
            for sign in (-1., 1.):
                gap = work.abs(work.sub(work.op('scale', box.cols(dim), sign), point.cols(dim)))
                wins = work.gt(closest, gap)
                closest = work.choose(wins, gap, closest)
                nearest = work.choose(wins, work.op('scale', bases[dim], -sign), nearest)
        inside = work.op('le', distance, 1e-15)
        normal, signed = work.choose(inside, nearest, normal), work.choose(inside, work.neg(closest), distance)
        pos = work.sub(work.add(point, work.mul(work.op('scale', work.add(radius, signed), .5), normal)),
                       work.op('scale', offset, .5))
        dist = work.sub(work.sub(signed, radius), shift)
        results.append((work.choose(generated, dist, margin) if slot else dist, pos, normal))
        work.keep(*results[-1])
        outer.owned.extend(work.owned)
        work = outer
    work.keep(*(value for record in results for value in record))
    parent.owned.extend(work.owned)
    return results


def _closest(work, first, second, start, end):
    def safe_inverse(value):
        return work.recip(work.choose(work.gt(value, work.fill(value, 0.)), value, 1e-15))

    def project(origin, tip, target):
        delta = work.sub(tip, origin)
        param = work.mul(work.dot(work.sub(target, origin), delta), safe_inverse(work.dot(delta, delta)))
        bounded = work.extra('clamp01', work.temp(*param.shape), param)
        point = work.add(origin, work.mul(delta, bounded))
        gap = work.sub(target, point)
        return point, work.dot(gap, gap)

    axis, length = work.normalize(work.sub(second, first))
    cap_axis, cap_length = work.normalize(work.sub(end, start))
    extent, cap_extent = (work.op('scale', value, .5) for value in (length, cap_length))
    middle, cap_middle = work.add(first, work.mul(axis, extent)), work.add(start, work.mul(cap_axis, cap_extent))
    delta = work.sub(middle, cap_middle)
    cosine = work.dot(axis, cap_axis)
    cap_projection = work.dot(cap_axis, delta)
    inverse = safe_inverse(work.sub(work.fill(length, 1.), work.mul(cosine, cosine)))
    param = work.mul(work.sub(work.mul(cosine, cap_projection), work.dot(axis, delta)), inverse)
    cap_param = work.add(cap_projection, work.mul(param, cosine))
    point = work.add(middle, work.mul(axis, work.clip(param, extent)))
    cap_point = work.add(cap_middle, work.mul(cap_axis, work.clip(cap_param, cap_extent)))
    corrected, square = project(first, second, cap_point)
    cap_corrected, cap_square = project(start, end, point)
    wins = work.gt(cap_square, square)
    return work.choose(wins, corrected, point), work.choose(wins, cap_point, cap_corrected)


def emit_capsule_convex(cx, center, half, radius, hull, empty):
    """Vector-only local-space contact for one unpadded Convex; caller owns returned tiles."""
    work = _Work(cx)
    start, end = work.sub(center, half), work.add(center, half)
    best = work.fill(radius, -float('inf'))
    width = hull.face.shape[1]
    face, normal = work.temp(3, width), work.temp(1, 3)
    for target in (face, normal):
        cx.issue('fill', target, target, 0.)
    for indices, vector in zip(hull.face, hull.face_normal, strict=True):
        candidate = work.constant([vector])
        vertices = work.constant(hull.vert[indices].T)
        origin = work.constant([hull.vert[indices[0]]])
        support = work.sub(work.dot(work.sub(center, origin), candidate), work.abs(work.dot(half, candidate)))
        wins = work.gt(support, best)
        best, face, normal = (work.choose(wins, new, old) for new, old in (
            (support, best), (vertices, face), (candidate, normal)))
        work.keep(best, face, normal, start, end)
    prev = work.temp(3, width)
    cx.issue('copy', prev.cols(0), face.cols(width - 1))
    cx.issue('copy', prev.cols(1, width - 1), face.cols(0, width - 1))

    def column(vector):
        result = work.temp(3, 1)
        for dim in range(3):
            cx.issue('copy', result.rows(dim, 1), vector.cols(dim))
        return result

    def row(table, col):
        return work.join(*(table.rows(dim, 1).cols(col) for dim in range(3)))

    planes = work.cross(work.sub(face, prev), column(normal))
    clipped, valid = _convex.emit_clip_edge_to_planes(cx, column(start), column(end), prev, planes)
    work.own(clipped)
    work.own(valid)
    face_dist, positions = [], []
    for slot in range(2):
        surface = work.sub(row(clipped, slot), work.mul(normal, radius))
        depth = work.dot(work.sub(surface, row(face, 0)), normal)
        face_dist.append(depth)
        positions.append(work.sub(surface, work.mul(normal, work.op('scale', depth, .5))))
    best = work.fill(radius, float('inf'))
    edge_point = edge_delta = work.fill(center, 0.)
    adjacent = [work.fill(center, 0.), work.fill(center, 0.)]
    for edge, neighbors in zip(hull.edge, hull.edge_face_normal, strict=True):
        first, second = (work.constant([hull.vert[index]]) for index in edge)
        point, cap = _closest(work, first, second, start, end)
        delta = work.sub(point, cap)
        square = work.dot(delta, delta)
        wins = work.gt(best, square)
        adjacent = [work.choose(wins, work.constant([vector]), old) for vector, old in
                    zip(neighbors, adjacent, strict=True)]
        best, edge_point, edge_delta = (work.choose(wins, new, old) for new, old in (
            (square, best), (point, edge_point), (delta, edge_delta)))
        work.keep(start, end, valid, normal, *positions, *face_dist, best, edge_point, edge_delta, *adjacent)
    direction, length = work.normalize(edge_delta)
    front = work.mul(*(work.op('lt', work.dot(direction, vector), 0.) for vector in adjacent))
    edge_dist = work.sub(length, radius)
    near, far = work.minimum(*face_dist), work.neg(work.minimum(*(work.neg(value) for value in face_dist)))
    oblique = work.mul(work.op('ge', work.mul(length, length), 1e-6),
                       work.op('le', work.abs(work.dot(direction, normal)), .99))
    outside = work.add(work.op('ge', far, 0.), work.gt(edge_dist, far))
    prefer = work.add(work.gt(near, edge_dist), work.mul(oblique, outside))
    use = work.mul(work.mul(front, work.gt(length, work.fill(length, 0.))), work.add(work.op('lt', valid, 1.), prefer))
    # both clipped points only for an axis along the face (static.EDGE_TOL), else the deeper one in slot 0
    along = work.dot(half, normal)
    parallel = work.gt(work.op('scale', work.dot(half, half), EDGE_TOL * EDGE_TOL), work.mul(along, along))
    second = work.mul(work.op('lt', parallel, 1.), work.gt(face_dist[0], face_dist[1]))
    positions[0] = work.choose(second, positions[1], positions[0])
    dist = [work.choose(valid, work.choose(second, face_dist[1], face_dist[0]), empty.cols(0)),
            work.choose(work.mul(valid, parallel), face_dist[1], empty.cols(1))]
    edge_pos = work.sub(edge_point, work.mul(direction, work.op('scale', edge_dist, .5)))
    negative = work.neg(normal)
    result = ((work.choose(use, edge_dist, dist[0]), work.choose(use, edge_pos, positions[0]),
               work.choose(use, direction, negative)),
              (work.choose(use, empty.cols(1), dist[1]), positions[1], negative))
    work.keep(*(value for record in result for value in record))
    return result


def _pairs(cx, pairs, box):
    work = _Work(cx)

    def poses(field, index):
        return work.own(_conv.gather_static(cx, cx.fields[field], [pair[index] for pair in pairs]))

    cap, origin = (poses('geom_xpos', index) for index in (1, 2))
    rot, matrix = (poses('geom_xmat', index) for index in (1, 2))
    axis = work.join(*(rot.cols(3 * dim + 2) for dim in range(3)))
    axis, center = (work.own(_math.emit_mat_t_vec(cx, matrix, vector)) for vector in (axis, work.sub(cap, origin)))
    work.keep(origin, matrix, axis, center)
    sizes = work.constant([pair[3] for pair in pairs])
    radius, length = sizes.cols(0), sizes.cols(1)
    empty = work.constant([[max(1., value) for value in pair[6]] for pair in pairs])
    if box:
        results = _box(work, center, axis, radius, length, work.constant([pair[5] for pair in pairs]), empty.cols(1))
    else:
        results = emit_capsule_convex(cx, center, work.mul(axis, length), radius, pairs[0][5], empty)
        work.owned.extend(value for record in results for value in record)
    for slot, (distance, position, normal) in enumerate(results):
        local = _Work(cx)
        world = local.add(origin, local.mv(matrix, position))
        frame = local.temp(len(pairs), 9)
        _frame(cx, local.mv(matrix, normal), frame)
        indices = [pair[0].start + slot for pair in pairs]
        for name, value in (('cand_dist', distance), ('cand_pos', world), ('cand_frame', frame)):
            _conv.scatter_static(cx, cx.fields[name], indices, value)
        local.keep()
    work.keep()


_STANDALONE_BOX_BATCH = 24


def emit(cx, model, *, box_batch=64):
    pairs = tables(model.cast(np.float32))
    boxes = [pair for pair in pairs if pair[4]]
    for start in range(0, len(boxes), box_batch):
        _pairs(cx, boxes[start:start + box_batch], True)
    for pair in pairs:
        if not pair[4]:
            _pairs(cx, [pair], False)


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if tables(model) else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)
    if tables(model):
        emit(cx, model, box_batch=_STANDALONE_BOX_BATCH)
        compact.emit_compact(cx, layout, make_contact_params(model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        compact.execute_ops(slots, ops, _convex.execute_ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        _convex.slot_bound(cx), kernel,
                        shapes[:inputs], tuple(np.int32 if name in compact._INT else np.float32 for name in reads),
                        input_names=reads, output_names=writes)


def build(m, G=1):
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        dims = f'ngeom={m.ngeom}, npair={make_contact_layout(m).npair}, G={G}'
        raise _conv.CapacityError(f'capsule_convex: {dims}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
