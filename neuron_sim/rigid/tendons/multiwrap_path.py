# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: local ordered chain records.
"""Local path records for whole site-to-site chains of cylinders."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons.tendon_chain import kernel as chain_ops
from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_mat_vec
from neuron_sim.rigid.tendons.tendon.static import chain_indices
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="multiwrap_path",
    summary="Local path records for whole site-to-site chains of cylinders.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_multiwrap_path', ('site_xpos', 'geom_xpos', 'geom_xmat'),
                  ('path_obj', 'path_xpos', 'ten_wrapnum'))


def _route(work, points, guides, graph):
    rows, inc, out, tables, keep, positive, segments = chain_ops._graph(work, points, guides, graph)
    valid, between, distance, *checks = tables
    zero = work.const(points[0].cols(0), 0)
    one = work.const(zero, 1)
    nodes = [work.choose(sign, work.const(zero, 2 * idx + 1), 2 * idx + 2) for idx, sign in enumerate(positive)]
    touched = chain_ops._funnel(work, graph, checks, keep, positive, zero, one)
    funnel = [work.choose(mask, node, 0.) for mask, node in zip(touched, nodes, strict=True)]
    consistent = chain_ops._pieces(work, graph, funnel, inc, out, valid, zero, one)[0]
    path = [work.choose(mask, node, 0.) for mask, node in zip(keep[1:-1], nodes, strict=True)]
    for allowed in (between, valid):
        found, choice = chain_ops._dp(work, graph, allowed, distance, inc, out, zero)
        path = [work.choose(found, new, old) for new, old in zip(choice, path, strict=True)]
    path = [work.choose(consistent, new, old) for new, old in zip(funnel, path, strict=True)]
    _, active, arcs = chain_ops._pieces(work, graph, path, inc, out, valid, zero, one)
    return rows, segments, path, active, arcs, distance


def _records(cx, chain, site_xpos, geom_xpos, geom_xmat, obj, xpos, count):
    _, _, sites, geom, side, _, _, graph = chain
    work = chain_ops._Work(cx)
    start, end = (site_xpos.rows(int(idx), 1) for idx in sites)
    centers = [geom_xpos.rows(int(idx), 1) for idx in geom]
    origin, frame = centers[0], geom_xmat.rows(int(geom[0]), 1)

    def local(point):
        return work.own(emit_mat_t_vec(cx, frame, work.sub(point, origin)))

    points = [local(point) for point in (start, *centers, end)]
    guides = [local(site_xpos.rows(int(idx), 1)) for idx in side]
    rows, segments, path, active, arcs, distance = _route(work, points, guides, graph)
    zero = work.const(start.cols(0), 0.)
    total = zero
    prefixes = []
    for element in range(1, len(points)):
        for edge, straight in distance.items():
            if graph.elem[edge[1]] == element:
                total = work.add(total, work.choose(active[edge], straight, 0.))
        if element < len(points) - 1:
            arrival = total
            total = work.add(total, arcs[element])
            prefixes.append((arrival, total))
    valid = work.gt(total, work.const(zero, 1e-15))
    dz = work.sub(points[-1].cols(2), points[0].cols(2))
    slope = work.choose(valid, work.mul(dz, work.inv(work.choose(valid, total, 1.))), 0.)
    cx.issue('copy', xpos.rows(0, 1), start)
    for row in range(1, 2 + 2 * len(geom)):
        cx.issue('copy', xpos.rows(row, 1), end)
    cx.issue('fill', count, count, 2)
    rank = zero
    constant = work.own(cx.temp(1, 1, nl.int32))
    for idx, node in enumerate(path):
        enabled = work.gt(node, zero)
        contacts = []
        for endpoint, prefix in zip((1, 0), prefixes[idx], strict=True):
            edges = [edge for edge in rows if graph.elem[edge[endpoint]] == idx + 1]
            masks = [work.stack((active[edge], active[edge])) for edge in edges]
            xy = work.pick(masks, [segments[endpoint].rows(rows[edge], 1) for edge in edges])
            height = work.add(points[0].cols(2), work.mul(slope, prefix))
            point = work.stack((xy.cols(0), xy.cols(1), height))
            contacts.append(work.add(work.own(emit_mat_vec(cx, frame, point)), origin))
        for slot in range(idx + 1):
            take = work.mul(enabled, work.same(rank, work.const(zero, slot)))
            cx.issue('fill', constant, constant, int(geom[idx]))
            for offset, contact in enumerate(contacts, 1):
                row = 2 * slot + offset
                cx.issue('copy_if', obj.rows(row, 1), constant, take)
                for axis in range(3):
                    cx.issue('copy_if', xpos.rows(row, 1).cols(axis), contact.cols(axis), take)
            cx.issue('fill', constant, constant, 4 + 2 * slot)
            cx.issue('copy_if', count, constant, take)
        rank = work.add(rank, enabled)
    work.finish()


def emit(cx, model, site_xpos, geom_xpos, geom_xmat):
    """Return owned (obj, xpos, count) without writing the borrowed poses or public tables.

    Each tendon occupies 2 + 2 * max_chain_length rows. Only its count-row prefix
    is valid; tendons other than whole multi-cylinder chains have count zero.
    """
    chains = [chain for chain in chain_indices(model) if model.tendon_num[chain[0]] == len(chain[3]) + 2]
    stride = max((2 + 2 * len(chain[3]) for chain in chains), default=2)
    obj = cx.temp(model.ntendon * stride, 1, nl.int32)
    xpos = cx.temp(model.ntendon * stride, 3)
    count = cx.temp(model.ntendon, 1, nl.int32)
    for tile, value in ((obj, -1), (xpos, 0.), (count, 0)):
        cx.issue('fill', tile, tile, value)
    for chain in chains:
        tendon = int(chain[0])
        _records(cx, chain, site_xpos, geom_xpos, geom_xmat, obj.rows(tendon * stride, stride),
                 xpos.rows(tendon * stride, stride), count.rows(tendon, 1))
    return obj, xpos, count


def build(model, G=1):
    cx = _conv.Context(G)
    fields = (cx.temp(model.nsite, 3), cx.temp(model.ngeom, 3), cx.temp(model.ngeom, 9))
    targets = tuple(tile.slot for tile in emit(cx, model, *fields))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(targets)

    @nki.jit
    def kernel(site_xpos, geom_xpos, geom_xmat):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((site_xpos, geom_xpos, geom_xmat)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(fields)])
