"""Box contacts in relative coordinates; rows span pairs, columns span components or vertices."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.convex_ccd.narrowphase_box_box.static import BINDING, tables


class _Work(_convex._Work):
    def join(self, *columns):
        return self.own(_math._join(self.cx, *columns))

    def dot(self, left, right):
        return self.own(_math.emit_dot3(self.cx, left, right))

    def mv(self, matrix, vector):
        return self.own(_math.emit_mat_vec(self.cx, matrix, vector))

    def transpose(self, matrix):
        return self.own(_math.emit_mat_t(self.cx, matrix))

    def pick(self, number, entries):
        result = entries[0]
        for index, entry in enumerate(entries[1:], 1):
            result = self.choose(self.op('ge', number, index), entry, result)
        return result

    def coord(self, number, vector, offset=0):
        return self.pick(number, [vector.cols((index + offset) % 3) for index in range(3)])

    def clip(self, value, bound):
        lower = self.op('neg', bound)
        value = self.choose(self.op('greater', lower, value), lower, value)
        return self.choose(self.op('greater', value, bound), bound, value)


def _argmax(work, values):
    best = values[0]
    index = work.op('fill', best, 0.)
    for ordinal, entry in enumerate(values[1:], 1):
        wins = work.op('greater', entry, best)
        index = work.choose(wins, work.op('fill', best, ordinal), index)
        best = work.choose(wins, entry, best)
    return index, best


def _sat(cx, rot, trans, pos21, pos12, size1, size2, limit):
    work = _Work(cx)
    op = work.op
    faces = []
    for matrix, center, own, other in ((rot, pos21, size1, size2), (trans, pos12, size2, size1)):
        sep = op('sub', op('sub', op('abs', center), own), work.mv(op('abs', matrix), other))
        faces.extend(sep.cols(axis) for axis in range(3))
    face, sep_face = _argmax(work, faces)
    code, best = face, sep_face
    hit = op('lt', op('greater', best, limit), 1.)
    normal = op('fill', pos21, 0.)
    zero = op('fill', face, 0.)
    one = op('fill', face, 1.)
    bases = [work.join(*(one if axis == index else zero for axis in range(3))) for index in range(3)]
    face_axis = work.pick(face, [*bases, *(trans.cols(3 * index, 3) for index in range(3))])
    for first in range(3):
        for second in range(3):
            axis = work.own(_math.emit_cross(cx, bases[first], trans.cols(3 * second, 3)))
            square = work.dot(axis, axis)
            valid = op('ge', square, 1e-7)
            inverse = work.own(emit_rsqrt(cx, work.choose(valid, square, 1.)))
            axis = op('mul', axis, inverse)
            local = work.mv(trans, axis)
            cx.issue('fill', local.cols(second), local.cols(second), 0.)
            sep = op('sub', op('sub', op('abs', work.dot(pos21, axis)), work.dot(op('abs', axis), size1)),
                     work.dot(op('abs', local), size2))
            hit = op('mul', hit, op('lt', op('mul', valid, op('greater', sep, limit)), 1.))
            wins = op('mul', valid, op('greater', op('sub', sep, op('scale', op('abs', sep), 1e-6)), best))
            best = work.choose(wins, sep, best)
            code = work.choose(wins, op('fill', code, 6 + first * 3 + second), code)
            normal = work.choose(wins, axis, normal)
            work.keep(face, sep_face, face_axis, *bases, best, code, normal, hit)
    alias = op('greater', op('abs', work.dot(normal, face_axis)), op('fill', best, .99))
    cutoff = op('offset', op('add', sep_face, op('scale', op('abs', sep_face), .05)), 1e-15)
    code = work.choose(op('mul', alias, op('greater', cutoff, best)), face, code)
    normal = work.choose(op('lt', work.dot(normal, pos21), 0.), op('neg', normal), normal)
    work.keep(hit, code, normal)
    return hit, code, normal


def _edge(cx, rot, trans, center, size1, size2, code, normal):
    work = _Work(cx)
    op = work.op
    first = op('add', op('ge', code, 9.), op('ge', code, 12.))
    second = op('sub', op('offset', code, -6.), op('scale', first, 3.))
    direction = work.pick(second, [trans.cols(3 * index, 3) for index in range(3)])
    cosine = work.coord(first, direction)
    denom = op('offset', op('neg', op('mul', cosine, cosine)), 1.)
    inverse = work.own(emit_recip(cx, work.choose(op('ge', denom, 1e-15), denom, 1.)))
    sizes = work.coord(first, size1), work.coord(second, size2)

    def support(axis, along, size):
        mask = work.join(*(op('lt', op('abs', op('offset', along, -index)), .5) for index in range(3)))
        point = work.choose(op('ge', axis, 0.), size, op('neg', size))
        point = work.choose(op('lt', mask, .5), point, 0.)
        alternate = work.choose(op('lt', op('abs', axis), 1e-5), op('neg', point), point)
        return mask, (point, alternate)

    mask, corners = support(normal, first, size1)
    _, opposites = support(work.mv(trans, normal), second, size2)
    others = [op('sub', center, work.mv(rot, opposite)) for opposite in opposites]
    best = mid = depth = None
    for corner in corners:
        for other in others:
            delta = op('sub', other, corner)
            proj1, proj2 = work.coord(first, delta), work.dot(direction, delta)
            param = op('mul', op('sub', proj1, op('mul', cosine, proj2)), inverse)
            param = work.clip(work.choose(op('ge', denom, 1e-15), param, 0.), sizes[0])
            param = work.clip(op('sub', op('mul', cosine, param), proj2), sizes[1])
            start = op('add', corner, op('mul', mask, work.clip(op('add', proj1, op('mul', cosine, param)), sizes[0])))
            end = op('add', other, op('mul', direction, param))
            gap = op('sub', end, start)
            square = work.dot(gap, gap)
            midpoint = op('scale', op('add', start, end), .5)
            distance = work.dot(gap, normal)
            if best is None:
                best, mid, depth = square, midpoint, distance
            else:
                closer = op('greater', best, square)
                best, mid, depth = (work.choose(closer, new, old) for new, old in
                                    ((square, best), (midpoint, mid), (distance, depth)))
            work.keep(first, direction, cosine, denom, inverse, *sizes, mask, *corners, *others, best, mid, depth)
    work.keep(mid, depth)
    return mid, depth


def _rank(work, mask):
    rows, width = mask.shape
    keys = work.op('sub', work.op('scale', mask, 32.), work.ramp(width))
    top = work.temp(rows, 8)
    index = work.temp(rows, 8, nl.uint32)
    for row in range(rows):
        work.extra('max8', top.rows(row, 1), keys.rows(row, 1))
        work.extra('find8', index.rows(row, 1), keys.rows(row, 1), top.rows(row, 1))
    return index


def _gather(work, src, index):
    result = work.temp(*index.shape)
    work.cx.ops.append(('box_gather', result.ref(), src.ref(), index.ref()))
    work.cx.instructions['GpSimd'] += result.shape[0] * work.cx.G
    return result


def _clip_plane(cx, poly, count, coord, side, limit):
    work = _Work(cx)
    op = work.op
    rows = count.shape[0]
    ramp = work.ramp(8)
    valid = op('greater', count, ramp)
    more = op('greater', count, op('offset', ramp, 1.))

    def following(value):
        rotated = work.join(value.cols(1, 7), value.cols(0))
        return work.choose(more, rotated, value.cols(0))

    def interleave(first, second):
        return work.join(*(tile.cols(index) for index in range(8) for tile in (first, second)))

    depth = op('sub', op('scale', poly[coord], side), limit)
    other = following(depth)
    crossing = op('add', op('mul', op('lt', depth, 0.), op('greater', other, op('fill', other, 0.))),
                  op('mul', op('lt', other, 0.), op('greater', depth, op('fill', depth, 0.))))
    denom = work.choose(crossing, op('sub', depth, other), 1.)
    fraction = op('mul', depth, work.own(emit_recip(cx, denom)))
    keep = interleave(op('mul', valid, op('le', depth, 0.)), op('mul', valid, crossing))
    order = _rank(work, keep)
    points = []
    for value in poly:
        split = op('add', value, op('mul', fraction, op('sub', following(value), value)))
        points.append(_gather(work, interleave(value, split), order))
    count = work.temp(rows, 1)
    cx.issue('sum_cols', count, keep)
    work.keep(*points, count)
    return points, count


def _face(cx, matrix, center, size, incsize, face, margin):
    work = _Work(cx)
    op = work.op
    sign = work.choose(op('ge', work.coord(face, center), 0.), op('fill', face, 1.), -1.)
    axes = [op('mul', work.pick(face, [matrix.cols(3 * ((index + offset) % 3), 3) for index in range(3)]), incsize)
            for offset in (1, 2, 0)]
    row = work.pick(face, [matrix.cols(3 * index, 3) for index in range(3)])
    incident, _ = _argmax(work, [op('abs', row.cols(index)) for index in range(3)])
    incsign = work.choose(op('le', op('mul', sign, work.coord(incident, row)), 0.), op('fill', sign, 1.), -1.)
    poly, extents = [], []
    for coord, offset in enumerate((1, 2, 0)):
        extent = work.coord(face, size, offset)
        extents.append(extent)
        base = op('add', work.coord(face, center, offset), op('mul', incsign, work.coord(incident, axes[coord])))
        du, dv = (work.coord(incident, axes[coord], shift) for shift in (1, 2))
        if coord == 2:
            base = op('sub', op('mul', sign, base), extent)
            du, dv = op('mul', sign, du), op('mul', sign, dv)
        plus, minus = op('add', base, du), op('sub', base, du)
        empty = op('fill', face, 0.)
        poly.append(work.join(op('add', plus, dv), op('add', minus, dv), op('sub', minus, dv),
                              op('sub', plus, dv), empty, empty, empty, empty))
    count = op('fill', face, 4.)
    for coord in (0, 1):
        for side in (1., -1.):
            work.keep(*poly, count, *extents, sign)
            poly, count = _clip_plane(cx, poly, count, coord, side, extents[coord])
            for tile in (*poly, count):
                work.own(tile)
    tol = op('scale', op('add', *(op('mul', value, value) for value in extents[:2])), 1e-10)
    valid = op('mul', op('greater', count, work.ramp(8)), op('lt', op('greater', poly[2], margin), 1.))
    for point in range(1, 8):
        dx, dy = (op('sub', value.cols(0, point), value.cols(point)) for value in poly[:2])
        close = op('greater', tol, op('add', op('mul', dx, dx), op('mul', dy, dy)))
        duplicate = work.sum(op('mul', close, valid.cols(0, point)))
        cx.issue('mul', valid.cols(point), valid.cols(point), op('lt', duplicate, 1.))
    order = _rank(work, valid)
    valid, *poly = [_gather(work, value, order) for value in (valid, *poly)]
    depth = poly[2]
    poly[2] = op('mul', sign, op('add', extents[2], op('scale', depth, .5)))
    local = [work.pick(face, [poly[(coord - index + 2) % 3] for index in range(3)]) for coord in range(3)]
    work.keep(valid, depth, *local, sign)
    return valid, depth, local, sign


def _pairs(cx, pairs):
    work = _Work(cx)
    op = work.op

    def poses(name, column):
        return work.own(_conv.gather_static(cx, cx.fields[name], [pair[column] for pair in pairs]))

    def constant(values):
        result = work.temp(len(pairs), len(values[0]))
        for row, record in enumerate(values):
            for col, value in enumerate(record):
                target = result.rows(row, 1).cols(col)
                cx.issue('fill', target, target, float(value))
        return result

    size1, size2 = (constant([pair[column] for pair in pairs]) for column in (3, 4))
    margin = constant([[pair[5]] for pair in pairs])
    limit = constant([[pair[5] + np.float32(1e-6) * (pair[3].sum() + pair[4].sum())] for pair in pairs])
    pos1, pos2 = (poses('geom_xpos', index) for index in (1, 2))
    mat1, mat2 = (poses('geom_xmat', index) for index in (1, 2))
    rot = work.own(_math.emit_mat_mat(cx, work.transpose(mat1), mat2))
    trans = work.transpose(rot)
    pos21 = work.own(_math.emit_mat_t_vec(cx, mat1, op('sub', pos2, pos1)))
    pos12 = work.own(_math.emit_mat_t_vec(cx, mat2, op('sub', pos1, pos2)))
    hit, code, axis = _sat(cx, rot, trans, pos21, pos12, size1, size2, limit)
    for tile in (hit, code, axis):
        work.own(tile)
    mid, edge_depth = _edge(cx, rot, trans, pos21, size1, size2, code, axis)
    work.own(mid)
    work.own(edge_depth)
    edge_pos = op('add', pos1, work.mv(mat1, mid))
    edge_normal = work.mv(mat1, axis)
    edge = op('ge', code, 6.)
    ref1 = op('lt', code, 3.)
    face = work.choose(ref1, code, op('offset', code, -3.))
    mat = work.choose(ref1, mat1, mat2)
    origin = work.choose(ref1, pos1, pos2)
    valid, depth, local, sign = _face(cx, work.choose(ref1, rot, trans), work.choose(ref1, pos21, pos12),
                                     work.choose(ref1, size1, size2), work.choose(ref1, size2, size1), face, margin)
    for tile in (valid, depth, *local, sign):
        work.own(tile)
    columns = work.transpose(mat)
    normal = op('mul', work.pick(face, [columns.cols(index * 3, 3) for index in range(3)]),
                work.choose(ref1, sign, op('neg', sign)))
    frame = work.temp(len(pairs), 9)
    _frame(cx, work.choose(edge, edge_normal, normal), frame)
    world = []
    for index in range(3):
        terms = [op('mul', local[col], mat.cols(index * 3 + col)) for col in range(3)]
        world.append(op('add', origin.cols(index), op('add', op('add', *terms[:2]), terms[2])))
    valid = op('mul', valid, op('lt', edge, 1.))
    cx.issue('copy_if', valid.cols(0), op('lt', op('greater', edge_depth, limit), 1.), edge)
    valid = op('mul', valid, hit)
    cx.issue('copy_if', depth.cols(0), edge_depth, edge)
    for index, coord in enumerate(world):
        cx.issue('copy_if', coord.cols(0), edge_pos.cols(index), edge)
    inactive = constant([[max(CONTACT_INACTIVE_DIST, pair[6])] for pair in pairs])
    distance = work.choose(valid, depth, inactive)
    world = [work.choose(valid, coord, 0.) for coord in world]
    for point in range(8):
        indices = [pair[0].start + point for pair in pairs]
        position = work.join(*(value.cols(point) for value in world))
        basis = work.choose(valid.cols(point), frame, 0.)
        for field, src in (('cand_dist', distance.cols(point)), ('cand_pos', position), ('cand_frame', basis)):
            _conv.scatter_static(cx, cx.fields[field], indices, src)
    work.keep()


def emit(cx, model, batch_pairs=None):
    """Write eight candidates per pair into resident fields, without applying pair_hit or truncation."""
    pairs = tables(model.cast(np.float32))
    if not pairs:
        return
    width = len(pairs) if batch_pairs is None else batch_pairs
    if width < 1:
        raise ValueError('batch_pairs must be positive')
    for start in range(0, len(pairs), width):
        _pairs(cx, pairs[start:start + width])


def execute_ops(slots, ops):
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'box_gather':
            for group in range(slots[dst[0]].shape[1]):
                for offset in range(dst[2] - dst[1]):
                    nisa.nc_n_gather(dst=slots[dst[0]][:, group, dst[1]+offset, dst[3]:dst[4]],
                                     data=slots[left[0]][:, group, left[1]+offset, left[3]:left[4]],
                                     indices=slots[right[0]][:, group, right[1]+offset, right[3]:right[4]])
        else:
            compact.execute_ops(slots, (instruction,), _convex.execute_ops)


def _build(model, group, batch_pairs):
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
        emit(cx, model, batch_pairs)
        compact.emit_compact(cx, layout, make_contact_params(model))
    bound = cx.slot_bytes
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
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
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound, kernel,
                        shapes[:inputs], tuple(np.int32 if key in compact._INT else np.float32 for key in reads),
                        input_names=reads, output_names=writes)


def build(m, G=1, *, batch_pairs=None):
    def make():
        model = m.cast(np.float32)
        pairs = len(tables(model) or ())
        width = batch_pairs if batch_pairs is not None else max(1, pairs)
        while True:
            try:
                return _build(model, G, width)
            except _conv.CapacityError as error:
                if batch_pairs is not None or width == 1:
                    raise _conv.CapacityError(f'box_box: pairs={pairs}, batch={width}, G={G}: {error}') from error
                width = (width + 1) // 2

    return m.cache((__name__, G, batch_pairs), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
