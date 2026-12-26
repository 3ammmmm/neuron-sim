"""Plane contacts for boxes and convex assets, with four resident slots per pair."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.convex_ccd.narrowphase_plane_convex.static import BINDING, BOX_CORNER_ORDER, tables


def _table(work, values):
    values = np.asarray(values).reshape(-1)
    tile = work.temp(1, len(values))
    start = 0
    for end in range(1, len(values) + 1):
        if end < len(values) and values[end] == values[start]:
            continue
        part = tile.cols(start, int(end) - start)
        work.cx.issue('fill', part, part, float(values[start]))
        start = int(end)
    return tile


def _graph_anchor(cx, graph, height, direction):
    """Follow strict downhill successors; a walk has at most V-1 edges."""
    work = _convex._Work(cx)
    ids, neighbors, extrema = graph
    ramp = work.ramp(len(ids))
    best = work.temp(1, len(ids))
    for col, vertex in enumerate(ids):
        work.cx.issue('copy', best.cols(col), height.cols(int(vertex)))
    successor = ramp
    for row in neighbors.T[1:]:
        trial = work.temp(1, len(ids))
        for col, vertex in enumerate(ids[row]):
            work.cx.issue('copy', trial.cols(col), height.cols(int(vertex)))
        better = work.op('greater', best, trial)
        successor = work.choose(better, _table(work, row), successor)
        best = work.choose(better, trial, best)
        work.keep(ramp, successor, best)
    cell = work.op('fill', direction.cols(0), 0.)
    for axis in range(3):
        value = direction.cols(axis)
        digit = work.op('add', work.op('lt', value, -.4), work.op('le', value, .4))
        cell = work.op('add', work.op('scale', cell, 3.), digit)
    index = work.point(_table(work, extrema), cell, work.ramp(27))
    for _ in range(len(ids) - 1):
        work.keep(ramp, successor, index)
        index = work.point(successor, index, ramp)
    result = work.point(_table(work, ids), index, ramp)
    work.keep(result)
    return result


def _mesh_mask(cx, mesh, height, direction, ramp, lowest):
    work = _convex._Work(cx)
    degrees, normals, quads, graph, bisectors = mesh
    anchor = lowest if graph is None else work.own(_graph_anchor(cx, graph, height, direction))
    at = work.equal(anchor, ramp)

    def lookup(values):
        return work.sum(work.op('mul', _table(work, values), at))

    face = work.op('fill', anchor, 0.)
    degree = lookup(degrees)
    for slot in range(normals.shape[1]):
        axis = work.own(_math._join(work.cx, *(lookup(normals[:, slot, col]) for col in range(3))))
        alignment = work.own(_math.emit_dot3(work.cx, axis, direction))
        if slot == 0:
            best = alignment
        else:
            take = work.op('mul', work.op('ge', degree, slot + 1), work.op('greater', best, alignment))
            face = work.choose(take, work.op('fill', face, slot), face)
            best = work.choose(take, alignment, best)
        work.keep(at, degree, best, face)
    for vertex, first, second, axis in bisectors:
        tied = work.op('add', work.equal(face, work.op('fill', face, int(first))),
                       work.equal(face, work.op('fill', face, int(second))))
        tied = work.op('mul', tied, at.cols(int(vertex)))
        side = work.own(_math.emit_dot3(work.cx, direction, _table(work, axis)))
        face = work.choose(tied, work.choose(work.op('lt', side, 0.), work.op('fill', face, int(second)),
                                            float(first)), face)
        work.keep(at, face)
    chosen = work.op('fill', ramp, 0.)
    for slot in range(quads.shape[1]):
        active = work.equal(face, work.op('fill', face, slot))
        for corner in range(4):
            point = lookup(quads[:, slot, corner])
            chosen = work.op('add', chosen, work.op('mul', active, work.equal(ramp, point)))
            work.keep(at, face, chosen, active)
    allowed = work.op('mul', work.op('ge', chosen, 1.), work.op('le', height, 0.))
    result = work.op('ge', work.op('add', at, allowed), 1.)
    work.keep(result)
    return result


def _pair(cx, plane, solid, slots, vertices, mesh, bound, duplicate):
    work = _convex._Work(cx)
    positions, matrices = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    normal = work.own(_column(cx, matrices.rows(plane, 1), 2))
    rotation, center = matrices.rows(solid, 1), positions.rows(solid, 1)
    direction = work.own(_math.emit_mat_t_vec(cx, rotation, normal))
    poly, local = work.temp(3, len(vertices)), work.temp(3, 1)
    for axis in range(3):
        cx.issue('copy', poly.rows(axis, 1), _table(work, vertices[:, axis]))
        cx.issue('copy', local.rows(axis, 1), direction.cols(axis))
    height = work.dot(poly, local)
    delta = work.op('sub', center, positions.rows(plane, 1))
    distance = work.op('add', height, work.own(_math.emit_dot3(cx, delta, normal)))
    lowest = work.index(work.op('neg', height))
    ramp = work.ramp(len(vertices))
    allowed = (work.op('le', height, 0.) if mesh is None else
               work.own(_mesh_mask(cx, mesh, height, direction, ramp, lowest)))
    mask = work.op('mul', allowed, work.op('le', distance, bound))
    if mesh is None:
        count = work.op('fill', lowest, 0.)
        for col in BOX_CORNER_ORDER:
            hit = mask.cols(col)
            count = work.op('add', count, hit)
            cx.issue('mul', hit, hit, work.op('le', count, 4.))
    mask = work.choose(work.op('lt', work.sum(mask), .5), work.equal(ramp, lowest), mask)
    work.keep(mask, distance, poly, local, ramp, normal)
    selected = work.own(_convex.emit_manifold_points(cx, poly, mask, local))
    indices = work.op('copy', selected)
    remaining = mask
    unique, ordered = [], []
    for col in range(4):
        index = indices.cols(col)
        valid = work.op('fill', index, 1.)
        for previous in range(col):
            valid = work.op('mul', valid, work.op('lt', work.equal(index, indices.cols(previous)), .5))
        unique.append(valid)
        present = work.op('ge', work.sum(remaining), 1.)
        first = work.index(remaining)
        ordered.append((work.choose(present, first, indices.cols(0)), present))
        remaining = work.choose(work.equal(ramp, first), work.op('fill', ramp, 0.), remaining)
    missing = work.op('greater', work.sum(mask), work.sum(work.own(_math._join(cx, *unique))))
    frame = work.own(_frame(cx, normal))
    for col, slot in enumerate(slots):
        index = work.choose(missing, ordered[col][0], indices.cols(col))
        valid = work.choose(missing, ordered[col][1], unique[col])
        weights = work.equal(ramp, index)
        depth = work.sum(work.op('mul', weights, distance))
        xyz = work.sum(work.op('mul', poly, weights))
        vertex = work.own(_math._join(cx, *(xyz.rows(axis, 1) for axis in range(3))))
        world = work.op('add', center, work.own(_math.emit_mat_vec(cx, rotation, vertex)))
        midpoint = work.own(_math.emit_scale_add(cx, world, work.op('scale', depth, -.5), normal))
        for name, value in (('dist', work.choose(valid, depth, duplicate)), ('pos', midpoint), ('frame', frame)):
            cx.issue('copy', cx.fields['cand_' + name].rows(int(slot), 1), value)
    work.keep()


def emit(cx, model, constants=None):
    for planes, solids, slots, vertices, mesh, bounds, duplicates in tables(model.cast(np.float32)):
        for plane, solid, dest, bound, duplicate in zip(planes, solids, slots, bounds, duplicates, strict=True):
            _pair(cx, int(plane), int(solid), dest, vertices, mesh, float(bound.item()), float(duplicate.item()))


def execute_ops(tiles, ops):
    _contact_compact.execute_ops(tiles, ops, _convex.execute_ops)


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in _contact_compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if tables(model) else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in _contact_compact._INT else nl.float32)
    if tables(model):
        emit(cx, model)
        _contact_compact.emit_compact(cx, layout, make_contact_params(model))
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

    input_types = tuple(np.int32 if key in _contact_compact._INT else np.float32 for key in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        _convex.slot_bound(cx), kernel,
                        shapes[:inputs], input_types, input_names=reads, output_names=writes)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
