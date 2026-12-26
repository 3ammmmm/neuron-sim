# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched prism SAT; batched witness recovery; indexed tetrahedron/prism SAT.
"""One zero-margin tetrahedron/prism query per lane, without contact slots."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.convex_ccd.convex.kernel import _Work, execute_ops
from neuron_sim.contact.convex_ccd.convex_sat.kernel import _range
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_box_prism import _columns, _edge_witness, _gather, _unit
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="hfield_mesh_prism_source",
    summary="One zero-margin query of a height-field prism against a tetrahedral mesh hull per lane.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _constant(work, matrix):
    tile = work.temp(*matrix.shape)
    for row, col in np.ndindex(matrix.shape):
        cell = tile.rows(row, 1).cols(col)
        work.cx.issue('fill', cell, cell, float(matrix[row, col]))
    return tile


def _rotate(work, rotation, vectors):
    terms = [work.op('mul', rotation.cols(axis), vectors.rows(axis, 1)) for axis in range(3)]
    return work.op('add', work.op('add', terms[0], terms[1]), terms[2])


def _divmod(work, value, stride, count):
    """Decode a bounded grid coordinate by binary subtraction, without a reciprocal."""
    quotient = work.op('fill', value, 0.)
    for bit in reversed(range((int(count) - 1).bit_length())):
        step = 1 << bit
        take = work.op('ge', value, step * stride)
        quotient = work.op('add', quotient, work.op('scale', take, step))
        value = work.op('sub', value, work.op('scale', take, step * stride))
    return quotient, value


def _prism(work, hfield, source):
    heights, size = hfield.hfield_data, hfield.hfield_size
    rows, cols = heights.shape
    row, rem = _divmod(work, work.op('copy', source), 2 * (cols - 1), rows - 1)
    col, tri = _divmod(work, rem, 2, cols - 1)
    grid_x = _columns(work, col, work.op('add', col, tri), work.op('offset', col, 1.))
    next_row = work.op('offset', row, 1.)
    grid_y = _columns(work, work.op('sub', next_row, tri), row, next_row)
    indices = work.op('add', work.op('scale', grid_y, cols), grid_x)
    base = float(heights.flat[0] * size[2])
    top = work.op('fill', indices, base)
    for index, height in enumerate(heights.flat):
        elevation = float(height * size[2])
        if elevation != base:
            take = work.equal(indices, work.op('fill', indices, float(index)))
            top = work.choose(take, work.op('fill', top, elevation), top)
            work.keep(top, indices, grid_x, grid_y)
    prism = work.temp(3, 6)
    for axis, (grid, count) in enumerate(((grid_x, cols), (grid_y, rows))):
        value = work.op('offset', work.op('scale', grid, float(2 * size[axis] / (count - 1))), -float(size[axis]))
        for start in (0, 3):
            work.cx.issue('copy', prism.rows(axis, 1).cols(start, 3), value)
    bottom = prism.rows(2, 1).cols(0, 3)
    work.cx.issue('fill', bottom, bottom, -float(size[3]))
    work.cx.issue('copy', prism.rows(2, 1).cols(3, 3), top)
    return prism


def _axis(cx, prism, mesh, faces, normals, edges, mesh_edges):
    work = _Work(cx)
    crosses = [work.cross(edges, mesh_edges.cols(index)) for index in range(mesh_edges.shape[1])]
    axes, live = _unit(work, _columns(work, faces, normals, *crosses))
    work.keep(axes, live)
    lo, hi = (work.own(tile) for tile in _range(cx, axes, prism))
    mesh_lo, mesh_hi = (work.own(tile) for tile in _range(cx, axes, mesh))
    forward, backward = work.op('sub', mesh_lo, hi), work.op('sub', lo, mesh_hi)
    reverse = work.op('greater', backward, forward)
    scores = work.choose(live, work.choose(reverse, backward, forward), -3.4e38)
    index, ramp = work.index(scores), work.ramp(scores.shape[1])
    distance = work.point(scores, index, ramp)
    normal = work.point(work.choose(reverse, work.op('neg', axes), axes), index, ramp)
    work.keep(distance, normal)
    return distance, normal


def emit(cx, hfield, hull, hpos, hmat, mpos, mmat, source):
    """Borrow geom-local collision tables, world poses and an in-range int32 query index per lane."""
    if hull.vert.shape != (4, 3) or hull.edge.shape != (6, 2):
        raise ValueError('expected a tetrahedral mesh hull')
    work = _Work(cx)
    prism = _rotate(work, hmat, _prism(work, hfield, source))
    mesh = work.op('add', _rotate(work, mmat, _constant(work, hull.vert.T)), work.op('sub', mpos, hpos))
    normals = _rotate(work, mmat, _constant(work, hull.face_normal.T))
    starts, ends = (0, 1, 2, 3, 4, 5, 0, 1, 2), (1, 2, 0, 4, 5, 3, 3, 4, 5)
    edges = work.op('sub', _gather(work, prism, ends), _gather(work, prism, starts))
    faces, _ = _unit(work, _columns(work, work.cross(edges.cols(1), edges.cols(0)),
                                    work.cross(edges.cols(3), edges.cols(4)),
                                    work.cross(edges.cols(0, 3), edges.cols(6, 3))))
    mesh_start, mesh_end = hull.edge.T.tolist()
    mesh_edges = work.op('sub', _gather(work, mesh, mesh_end), _gather(work, mesh, mesh_start))
    work.keep(prism, mesh, normals, faces, edges, mesh_edges)
    distance, normal = (work.own(tile) for tile in _axis(cx, prism, mesh, faces, normals, edges.cols(0, 7), mesh_edges))
    shift = work.op('mul', normal, work.op('neg', distance))
    moved = work.op('add', mesh, shift)
    work.keep(distance, normal, prism, moved, shift, normals, faces)
    mesh_pt, mesh_cost = (work.own(tile) for tile in _edge_witness(cx, moved, mesh_start, mesh_end, faces,
                                                                  _gather(work, prism, (0, 3, 0, 1, 2))))
    prism_pt, prism_cost = (work.own(tile) for tile in _edge_witness(cx, prism, starts, ends, normals,
                                                                    _gather(work, moved, hull.face[:, 0].tolist())))
    touch = work.choose(work.op('greater', mesh_cost, prism_cost), prism_pt, mesh_pt)
    pos = work.op('add', hpos, work.op('sub', touch, work.op('scale', shift, .5)))
    frame = work.temp(1, 9)
    _frame(cx, _columns(work, *(normal.rows(axis, 1) for axis in range(3))), frame)
    valid, origin = work.op('lt', distance, 0.), work.temp(1, 1, nl.int32)
    cx.issue('copy', origin, source)
    work.keep(valid, origin, distance, pos, frame)
    return valid, origin, distance, pos, frame


def _build(m, G, hfield_id, mesh_id):
    tables = make_convex(m)
    cx = _conv.Context(G)
    inputs = [cx.temp(3, width) for width in (1, 3, 1, 3)] + [cx.temp(1, 1, nl.int32)]
    hull_id = tables.mesh_convex[mesh_id]
    if hull_id < 0:
        raise ValueError('mesh has no convex hull')
    refs = tuple(tile.ref() for tile in emit(cx, tables.hfields[hfield_id], tables.hulls[hull_id], *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(hpos, hmat, mpos, mmat, source):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((hpos, hmat, mpos, mmat, source)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for ref in refs:
            value = _conv._view(slots, ref)
            out = nl.ndarray(value.shape, value.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=value)
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += 10
    return _conv.Kernel('hfield_mesh_prism_source', ('hpos', 'hmat', 'mpos', 'mmat', 'source'),
                        ('valid', 'source', 'dist', 'pos', 'frame'), G, cx.instructions, cx.peak,
                        kernel, shapes[:5], ('float32',) * 4 + ('int32',))


def build(m, G=1, hfield_id=0, mesh_id=0):
    """Specialize on asset IDs and batch layout, never on a pose or query index."""
    return m.cache((__name__, G, hfield_id, mesh_id), lambda: _build(m, G, hfield_id, mesh_id))
