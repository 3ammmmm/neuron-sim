"""Window-local capsule contacts, with one reusable CCD workspace per partition."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.convex_ccd.convex.kernel import _Work
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import kernel as capsule_convex
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import kernel as convex
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.hfield import hfield_capsule_limit as _hfield_capsule_limit, hfield_interval_store as _hfield_interval_store
from neuron_sim.contact.hfield import hfield_capsule_prism as prism
from neuron_sim.contact.hfield.hfield_box_prism import _columns, _gather, _unit
from neuron_sim.contact.hfield.narrowphase_hfield_capsule.static import BINDING, tables
from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel as terrain
from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule.kernel import _weights
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import _closest, _Geometry
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout


def _column(work, field, geom, width):
    source = work.cx.fields[field].rows(int(geom), 1)
    target = work.temp(3, width)
    for axis in range(3):
        work.cx.issue('copy', target.rows(axis, 1), source.cols(width * axis, width))
    return target


def _window(cx, field, window, origin, rotation, center, matrix, size, margin, vertices, masks):
    work = _Work(cx)
    op = work.op
    delta = op('sub', center, origin)
    local = work.own(_math.emit_mat_t_vec(cx, rotation, delta))
    axis = work.own(_math.emit_mat_t_vec(cx, rotation, matrix))
    extent = op('offset', op('offset', op('scale', op('abs', axis), float(size[1])), float(size[0])), margin)
    lower, upper = op('sub', local, extent), op('add', local, extent)
    base = float(field.hfield_size[3])
    active = op('mul', op('ge', upper.cols(2), -base), op('le', lower.cols(2), float(field.hfield_size[2])))
    grid = terrain.emit_subgrid(work, field, terrain._height_blocks(work, field), lower, upper, window)
    for index, (points, valid) in enumerate(terrain.emit_prisms(work, grid, window, base, lower.cols(2), active)):
        for dim in range(2):
            valid = op('mul', valid, op('greater', upper.cols(dim), points[1 if dim else 0][dim]))
            valid = op('mul', valid, op('greater', points[2][dim], lower.cols(dim)))
        cx.issue('copy', masks.rows(index, 1), valid)
        for corner, point in enumerate(points):
            for dim, value in enumerate(point):
                cx.issue('copy', vertices[dim].rows(index, 1).cols(corner), value)
    work.keep()


class _EdgeWork(capsule_convex._Work):
    """Use the capsule-convex arithmetic with xyz in rows and the nine edges in columns."""

    cross3 = _Work.cross
    dot = _Work.dot


def _parallel_core(cx, relative, half, iterations):
    """Discrete core GJK: retain the endpoint signs for barycentric interpolation on a parallel face."""
    work = _Geometry(cx)
    op = work.op
    direction = op('scale', work.sum(relative), 1. / 6.)
    simplex = work.temp(3, 4)
    signs, indices, weights = (work.temp(1, 4) for _ in range(3))
    for tile in (simplex, signs, indices, weights):
        cx.issue('fill', tile, tile, 0.)
    live = work.constant(1.)
    state = (direction, simplex, signs, indices, weights, live)
    work.keep(*state)
    start = len(cx.ops)
    active = op('greater', weights, work.constant(0.))
    index = work.index(op('neg', work.dot(relative, direction)))
    vertex = work.point(relative, index, work.ramp(6))
    sign = work.sign(work.dot(half, direction))
    support = op('sub', vertex, op('mul', half, sign))
    duplicate = op('mul', active, op('mul', work.equal(index, indices), work.equal(sign, signs)))
    stop = op('lt', work.dot(direction, op('sub', direction, support)), 0.)
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', work.sum(duplicate), stop), 1.))
    insert = op('mul', live, work.equal(work.index(op('le', active, 0.)), work.ramp(4)))
    for tile, value in ((simplex, support), (signs, sign), (indices, index)):
        cx.issue('copy_if', tile, work.expand(value, tile.shape), work.expand(insert, tile.shape))
    bary, projected = _closest(work, tuple(simplex.rows(dim, 1) for dim in range(3)), op('add', active, insert))
    retained = op('greater', bary, work.constant(0.))
    count = work.sum(retained)
    first = work.point(simplex, work.index(retained), work.ramp(4))
    segment = op('sub', work.sum(op('mul', simplex, retained)), op('scale', first, 2.))
    perpendicular = work.cross(work.cross(segment, first), segment)
    projection = op('mul', perpendicular, work.inverse(work.dot(segment, segment)))
    line = work.equal(count, work.constant(2.))
    previous = work.dot(direction, direction)
    cx.issue('copy_if', weights, bary, work.expand(live, weights.shape))
    for dim, value in enumerate(projected):
        cx.issue('copy_if', direction.rows(dim, 1), work.choose(line, projection.rows(dim, 1), value), live)
    square = work.dot(direction, direction)
    full = op('ge', count, 4.)
    done = op('add', full, op('add', op('le', square, 1e-30), op('le', op('abs', op('sub', square, previous)), 0.)))
    cx.issue('copy_if', live, work.constant(0.), op('ge', done, 1.))
    cx.ops[start:] = [('ccd_loop', None, iterations, tuple(cx.ops[start:]))]
    work.keep(direction, signs, weights)
    core = op('mul', half, work.sum(op('mul', signs, weights)))
    work.keep(direction, core)
    return direction, core


def _witness(cx, vertices, poses, sizes, dist, point, frame, opt):
    """Recover the closest core and edge points without clipping against nearly parallel planes."""
    work = _EdgeWork(cx)
    tolerance = opt.ccd_tolerance
    origin, rotation, center, matrix = poses
    rotated = [work.mul(rotation.cols(dim), vertices.rows(dim, 1)) for dim in range(3)]
    relative = work.sub(work.add(work.add(*rotated[:2]), rotated[2]), work.sub(center, origin))
    start = _gather(work, relative, (0, 1, 2, 3, 4, 5, 0, 1, 2))
    edge = work.sub(_gather(work, relative, (1, 2, 0, 4, 5, 3, 3, 4, 5)), start)
    half = work.mul(matrix.cols(2), sizes.rows(1, 1))
    segment = work.op('scale', half, 2.)
    weights, _ = _weights(work, work.expand(segment, edge.shape), edge, work.sub(work.neg(half), start))
    along, across = weights[0]
    cores = work.sub(work.mul(segment, along), half)
    delta = work.sub(cores, work.add(start, work.mul(edge, across)))
    square = work.dot(delta, delta)
    best = work.index(work.neg(square))
    ramp = work.ramp(9)
    core = work.point(cores, best, ramp)
    vector = work.point(delta, best, ramp)
    work.keep(core, vector, relative, half)
    normal = work.temp(3, 1)
    for dim in range(3):
        cx.issue('copy', normal.rows(dim, 1), frame.cols(dim))
    radius = sizes.rows(0, 1)
    gap = work.add(dist, radius)
    residual = work.sub(vector, work.mul(normal, gap))
    separated = work.op('ge', gap, tolerance)
    on_edge = work.mul(work.op('le', work.dot(residual, residual), tolerance ** 2), separated)
    square = work.dot(vector, vector)
    inverse = work.own(emit_rsqrt(cx, work.choose(work.op('ge', square, 1e-30), square, 1.)))
    length = work.mul(square, inverse)
    offset = work.op('scale', work.add(length, radius), .5)
    middle = work.add(center, work.sub(core, work.mul(normal, offset)))
    cx.issue('copy_if', dist, work.sub(length, radius), on_edge)
    cx.issue('copy_if', point, middle, work.expand(on_edge, point.shape))
    work.keep(half, relative, normal, gap, separated, on_edge, core, vector, inverse, length, offset)
    direction, middle_core = (work.own(tile) for tile in _parallel_core(cx, relative, half, opt.ccd_iterations))
    parallel = work.op('le', work.abs(work.dot(normal, half)), tolerance)
    residual = work.add(direction, work.mul(normal, gap))
    agrees = work.op('le', work.dot(residual, residual), tolerance ** 2)
    use = work.mul(parallel, work.mul(agrees, separated))
    shift = work.mul(normal, work.op('scale', work.add(gap, radius), .5))
    cx.issue('copy_if', point, work.add(center, work.sub(middle_core, shift)), work.expand(use, point.shape))
    # The SAT witness is the closest pair only when the SAT axis is the exact one, and the axes the closest pair
    # competes with can score within float32 rounding of it (the gaps differ by the square of the normals'
    # angle). Two cases give contacts that differ from the closest pair:
    # - an axis normal to the core (vertex-to-core, edge-cross-core) puts the core witness at the midpoint of a
    #   clipped interval: the two ends of a prism edge almost parallel to the core give gaps about 1e-8 apart
    #   and normals about 7e-4 rad apart, and the wrong pick moves the contact by about 1e-4;
    # - a face axis with a core end puts the contact at the end's foot on the face, though the foot may lie
    #   just outside the prism (an end 1.5e-6 past an edge: gaps 4e-11 apart).
    # Neither passes the agreement tests above. The closest edge pair is exact in both, and its distance is not
    # above the SAT lower bound by more than the CCD tolerance: take its distance, normal and midpoint. The foot
    # test skips the SAT face itself (its plane holds the foot); where the foot lies on another face's plane it
    # lies on the shared edge, so both pairs are the same there and the sign test needs no margin.
    slope = work.dot(normal, half)
    tip = work.mul(half, work.choose(work.op('lt', slope, 0.), work.fill(slope, 1.), -1.))
    foot = work.sub(tip, work.mul(normal, gap))
    starts = _gather(work, relative, (0, 1, 2, 3, 4, 5, 0, 1, 2))
    edges = work.sub(_gather(work, relative, (1, 2, 0, 4, 5, 3, 3, 4, 5)), starts)
    faces, _ = _unit(work, _columns(work, work.cross(edges.cols(1), edges.cols(0)),
                                    work.cross(edges.cols(3), edges.cols(4)),
                                    work.cross(edges.cols(0, 3), edges.cols(6, 3))))
    beyond = work.dot(faces, work.sub(work.expand(foot, faces.shape), _gather(work, relative, (0, 3, 0, 1, 2))))
    other = work.op('lt', work.dot(faces, work.expand(normal, faces.shape)), 1. - 1e-4)
    outside = work.op('ge', work.sum(work.mul(work.op('greater', beyond, work.fill(beyond, 0.)), other)), 1.)
    near = work.op('le', work.sub(length, gap), tolerance)
    neither = work.op('le', work.add(use, on_edge), 0.)
    wrong = work.op('ge', work.add(parallel, outside), 1.)
    exact = work.mul(work.mul(wrong, near), work.mul(neither, separated))
    toward = work.mul(vector, inverse)
    cx.issue('copy_if', point, work.add(center, work.sub(core, work.mul(toward, offset))),
             work.expand(exact, point.shape))
    cx.issue('copy_if', dist, work.sub(length, radius), exact)
    witnessed = work.temp(1, 9)
    _frame(cx, _columns(work, *(toward.rows(dim, 1) for dim in range(3))), witnessed)
    cx.issue('copy_if', frame, witnessed, work.expand(exact, frame.shape))
    work.keep()


def _pair(cx, model, interval, row):
    hill, capsule, field, size, margin, window = row
    count = interval[1]
    margin = float(margin)
    work = _Work(cx)
    vertices = tuple(work.temp(count, 6) for _ in range(3))
    masks = work.temp(count, 1)
    pos = cx.fields['geom_xpos']
    mat = cx.fields['geom_xmat']
    axis = work.own(_math._join(cx, *(mat.rows(int(capsule), 1).cols(dim) for dim in (2, 5, 8))))
    _window(cx, field, window, pos.rows(int(hill), 1), mat.rows(int(hill), 1), pos.rows(int(capsule), 1),
            axis, size, margin, vertices, masks)
    poses = tuple(_column(work, name, geom, width) for geom in (hill, capsule)
                  for name, width in (('geom_xpos', 1), ('geom_xmat', 3)))
    dimensions = size.copy()
    dimensions[0] += margin
    sizes = terrain._constant(work, dimensions.reshape(3, 1))
    current = work.temp(3, 6)
    hits, distances, points, frames = records = tuple(work.temp(count, width) for width in (1, 1, 3, 9))
    for record in records:
        cx.issue('fill', record, record, 0.)
    start = len(cx.ops)
    valid, dist, point, frame = prism.emit(cx, current, *poses[:2], sizes, *poses[2:],
                                           ccd_iterations=model.opt.ccd_iterations,
                                           ccd_tolerance=model.opt.ccd_tolerance)
    _witness(cx, current, poses, sizes, dist, point, frame, model.opt)
    flag, packed = work.op('lt', dist, 0.), work.temp(1, 3)
    for dim in range(3):
        cx.issue('copy', packed.cols(dim), point.rows(dim, 1))
    if margin:
        cx.issue('offset', dist, dist, margin)
        cx.issue('add', packed, packed, work.op('scale', frame.cols(0, 3), .5 * margin))
    body = tuple(cx.ops[start:])
    outputs = (flag, dist, packed, frame)
    cx.ops[start:] = [('capsule_window', current.slot, tuple(tile.slot for tile in vertices),
                       (count, body, tuple((dst.slot, src.slot) for dst, src in zip(records, outputs, strict=True))))]
    cx.instructions['Vector'] += 7
    _math._release(cx, valid, dist, point, frame)
    work.keep(masks, *records)
    cx.issue('mul', hits, hits, masks)
    keep = hits
    if count > 50:
        pair = work.temp(count, 2, nl.int32)
        for dim, number in enumerate((hill, capsule)):
            cx.issue('fill', pair.cols(dim), pair.cols(dim), int(number))
        keep, source, *_ = _hfield_capsule_limit.emit(cx, hits, pair, distances, points, frames)
        work.own(keep)
        cx.release(source)
    candidates = tuple(cx.fields[name] for name in ('cand_dist', 'cand_pos', 'cand_frame'))
    _hfield_interval_store.emit(cx, *candidates, interval, keep, distances, points, frames)
    work.keep()


def emit(cx, model):
    """Write only the family intervals, independently of the compact-time pair mask."""
    table = tables(model)
    if table is not None:
        for interval, row in zip(table[1], table[2], strict=True):
            _pair(cx, model, interval, row)


def _visit(slots, dest, vertices, args):
    count, body, outputs = args

    def step(index):
        for dim, source in enumerate(vertices):
            nisa.tensor_copy(dst=slots[dest][:, :, dim:dim + 1, :], src=slots[source][:, :, nl.ds(index, 1), :],
                             engine=nisa.vector_engine)
        prism.execute_ops(slots, body)
        for target, source in outputs:
            nisa.tensor_copy(dst=slots[target][:, :, nl.ds(index, 1), :], src=slots[source], engine=nisa.vector_engine)

    nl.fori_loop(0, count, step, unroll=False)


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'capsule_window':
            _visit(slots, *instruction[1:])
        else:
            _hfield_capsule_limit.execute_ops(slots, (instruction,), terrain.execute_ops)


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    family_table = tables(model)
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if family_table is not None else writes

    def allocate(names):
        for name in names:
            cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)

    # Inputs take the first slots (the kernel loads args[index] into slots[index]). The contact outputs are
    # written only by compaction, which fills every row, so they are allocated after the window scratch is
    # released: with ncon_max = ncand they are as wide as the candidate table and would otherwise sit
    # unused in SBUF through the whole window traversal.
    allocate(reads)
    pending = tuple(name for name in writes if name not in reads)
    if family_table is not None:
        emit(cx, model)
    allocate(pending)
    if family_table is not None:
        compact.emit_compact(cx, layout, make_contact_params(model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), convex._broadcast_copies(cx)
    count = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return terrain.HFieldKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                                kernel, shapes[:count], tuple(np.int32 if key in compact._INT else np.float32
                                                              for key in reads), input_names=reads,
                                output_names=writes, sbuf_slot_bytes=cx.slot_bytes)


def build(m, G=1):
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        layout = make_contact_layout(m)
        raise _conv.CapacityError(f'{BINDING.segment}: G={G}, ngeom={m.ngeom}, ncand={layout.ncand}, '
                                  f'ncon_max={layout.ncon_max}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
