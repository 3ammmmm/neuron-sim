# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched local spool records. resident per-run records.
"""Current-frame local spool records, without writing the public path tables."""

from math import tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons.tendon_chain import kernel as chain
from neuron_sim.rigid.tendons.tendon_spool import kernel as spool_math
from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_mat_vec
from neuron_sim.rigid.tendons.tendon.static import spool_indices
from neuron_sim.types import Binding

BINDING = Binding('_spool_path_records', ('qpos', 'site_xpos', 'geom_xpos', 'geom_xmat', 'xaxis'),
                  ('ten_wrapnum', 'path_obj', 'path_xpos'))


def emit(cx, model, spool):
    """Emit one bounded run; return resident (count, objects, world positions) tiles."""
    _, _, sites, geom, side, _, _, joint, address, initial, graphs, paid_graph = spool
    work = chain._Work(cx)

    def field(name, row):
        return cx.fields[name].rows(int(row), 1)

    world = [field('site_xpos', sites[0]), *(field('geom_xpos', idx) for idx in geom), field('site_xpos', sites[1])]
    origin, frame = world[1], field('geom_xmat', geom[0])

    def local(point):
        return work.own(emit_mat_t_vec(cx, frame, work.sub(point, origin)))

    points = [local(point) for point in world]
    guides = [local(field('site_xpos', idx)) for idx in side]
    anchor, ref = spool_math._xy(points[0]), spool_math._xy(points[2])
    angle = work.angle(anchor, ref)
    zero = work.const(angle, 0.)
    axis = field('xaxis', joint)
    alignment = work.dot([frame.cols(idx) for idx in (2, 5, 8)], [axis.cols(idx) for idx in range(3)])
    delta = work.op('offset', cx.fields['qpos'].cols(int(address)), -float(model.qpos0[address]))
    predicted = work.op('offset', delta, float(initial))
    predicted = work.choose(work.op('lt', alignment, 0.), predicted, work.op('neg', predicted))
    turns = spool_math._round_turns(work, work.op('scale', work.sub(predicted, angle), 1. / tau))
    wind = work.add(angle, work.op('scale', turns, tau))
    positive = work.gt(wind, zero)

    def path(points, graph, drum=None):
        arcs, edges = spool_math._path(cx, points, guides, graph, drum)
        for tile in (*arcs, *(value for edge in edges.values() for value in edge)):
            work.own(tile)
        return arcs, edges

    plus, minus = (path(points[1:], graph) for graph in graphs)
    arcs = spool_math._select(work, positive, plus[0], minus[0])
    winding = {key: spool_math._select(work, positive, values, minus[1][key]) for key, values in plus[1].items()}
    exits = [edge for (src, _), edge in winding.items() if src == 0]
    contact = work.pick([work.stack((edge[0], edge[0])) for edge in exits], [edge[1] for edge in exits])
    radius = float(graphs[0].radius[0])
    square = work.dot(anchor, anchor)
    good = work.op('ge', square, 1e-15)
    safe = work.choose(good, square, 1.)
    inv = work.inv(safe)
    radicand = work.op('offset', square, -radius**2)
    signed = work.op('scale', work.root(work.floor(radicand, 0.)), radius)
    signed = work.choose(positive, signed, work.op('neg', signed))
    entry = []
    for base, perp in zip(anchor, (work.op('neg', anchor[1]), anchor[0]), strict=True):
        outer = work.mul(inv, work.add(work.op('scale', base, radius**2), work.mul(perp, signed)))
        inner = work.mul(base, work.op('scale', work.inv(work.root(safe)), radius))
        entry.append(work.choose(work.gt(radicand, zero), outer, inner))
    drum_angle = work.sub(work.sub(wind, work.angle(anchor, entry)), work.angle(spool_math._xy(contact), ref))
    end_square = work.dot(spool_math._xy(points[-1]), spool_math._xy(points[-1]))
    valid = work.either(work.invert(winding[0, len(points) - 2][0]), work.op('ge', end_square, radius**2))
    good = work.mul(work.mul(good, valid), work.const(zero, radius >= 1e-15))
    wound = work.mul(good, work.gt(work.choose(positive, drum_angle, work.op('neg', drum_angle)), zero))
    paid_arcs, paid_edges = path([points[0], *points[2:]], paid_graph, points[1])
    drum_arc = work.choose(wound, work.op('scale', work.op('abs', drum_angle), radius), 0.)
    arcs = [zero, drum_arc, *spool_math._select(work, wound, arcs[1:], paid_arcs[1:])]
    edges = {(0, 1): (wound, points[0].cols(0, 2), work.stack(entry), work.stack((zero, zero)))}
    for (src, dst), edge in winding.items():
        paid = paid_edges[src, dst]
        if src:
            edges[src + 1, dst + 1] = spool_math._select(work, wound, edge, paid)
        else:
            edges[1, dst + 1] = (work.mul(wound, edge[0]), *edge[1:])
            edges[0, dst + 1] = (work.mul(work.invert(wound), paid[0]), *paid[1:])
    result = _records(work, geom, world, frame, points, arcs, edges, zero)
    work.finish()
    return result


def _records(work, geom, world, frame, points, arcs, edges, zero):
    cx = work.cx

    def select_xy(options):
        return work.pick([work.stack((mask, mask)) for mask, _ in options], [xy for _, xy in options])

    cumulative = zero
    nodes = []
    for node, arc in enumerate(arcs):
        arrival = cumulative
        cumulative = work.add(arrival, arc)
        incoming = [(edge[0], edge[2]) for (_, dst), edge in edges.items() if dst == node]
        outgoing = [edge for (src, _), edge in edges.items() if src == node]
        if node:
            enabled = zero
            for mask, _ in incoming:
                enabled = work.add(enabled, mask)
            nodes.append((enabled, arrival, cumulative, select_xy(incoming),
                          select_xy([(edge[0], edge[1]) for edge in outgoing])))
        for mask, start, end, _ in outgoing:
            length = work.norm(work.diff(spool_math._xy(end), spool_math._xy(start)))
            cumulative = work.add(cumulative, work.choose(mask, length, 0.))

    good = work.gt(cumulative, work.const(zero, 1e-15))
    height = points[0].cols(2)
    slope = work.choose(good, work.mul(work.sub(points[-1].cols(2), height),
                                       work.inv(work.choose(good, cumulative, 1.))), 0.)
    capacity = 2 + 2 * len(geom)
    count, objects, positions = cx.temp(1, 1, nl.int32), cx.temp(capacity, 1, nl.int32), cx.temp(capacity, 3)
    cx.issue('fill', objects, objects, -1)
    cx.issue('fill', positions, positions, 0.)
    cx.issue('copy', positions.rows(0, 1), world[0])
    rank = zero
    for index, (active, arrival, departure, entry, exit_xy) in enumerate(nodes):
        sub = chain._Work(cx)
        pair = []
        for distance, xy in ((arrival, entry), (departure, exit_xy)):
            local = sub.stack((*spool_math._xy(xy), sub.add(height, sub.mul(slope, distance))))
            pair.append(sub.add(sub.own(emit_mat_vec(cx, frame, local)), world[1]))
        object_id = cx.temp(1, 1, nl.int32)
        cx.issue('fill', object_id, object_id, int(geom[index]))
        for slot in range(index + 1):
            mask = sub.mul(active, sub.same(rank, sub.const(rank, slot)))
            triple = sub.stack((mask, mask, mask))
            for offset, point in enumerate(pair):
                row = 1 + 2 * slot + offset
                cx.issue('copy_if', objects.rows(row, 1), object_id, mask)
                cx.issue('copy_if', positions.rows(row, 1), point, triple)
        cx.release(object_id)
        sub.finish()
        rank = work.add(rank, active)
    for slot in range(len(nodes) + 1):
        mask = work.same(rank, work.const(rank, slot))
        cx.issue('copy_if', positions.rows(1 + 2 * slot, 1), world[-1], work.stack((mask, mask, mask)))
    cx.issue('copy', count, work.op('offset', work.op('scale', rank, 2.), 2.))
    return count, objects, positions


def build(model, G=1, *, ordinal=0):
    """Produce input tiles for the ordinal-th spool run of each tendon, zero if absent."""
    return model.cache((__name__, G, ordinal), lambda: _build(model.cast(np.float32), G, ordinal))


def _build(model, group, ordinal):
    cx = _conv.Context(group)
    by_tendon = [[] for _ in range(model.ntendon)]
    for run in spool_indices(model):
        by_tendon[run[0]].append(run)
    runs = [grouped[ordinal] for grouped in by_tendon if 0 <= ordinal < len(grouped)]
    if not runs:
        raise ValueError('no spool runs at this ordinal')
    sizes = ((1, model.nq), (model.nsite, 3), (model.ngeom, 3), (model.ngeom, 9), (model.njnt, 3))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    capacity = max(2 + 2 * len(run[3]) for run in runs)
    rows = model.ntendon * capacity
    outputs = cx.temp(model.ntendon, 1, nl.int32), cx.temp(rows, 1, nl.int32), cx.temp(rows, 3)
    for tile, value in zip(outputs, (0, -1, 0.), strict=True):
        cx.issue('fill', tile, tile, value)
    for run in runs:
        tendon = run[0]
        for column, (dest, tile) in enumerate(zip(outputs, emit(cx, model, run), strict=True)):
            cx.issue('copy', dest.rows(tendon if column == 0 else tendon * capacity, tile.shape[0]), tile)
            cx.release(tile)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs)
    cx.instructions['DMA'] += len(sizes) + len(targets)

    @nki.jit
    def kernel(qpos, site_xpos, geom_xpos, geom_xmat, xaxis):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((qpos, site_xpos, geom_xpos, geom_xmat, xaxis)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(sizes)])
