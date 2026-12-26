# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: batched prism contacts; masked subgrid; batched row-major loop.
"""One height field against one sphere in NKI: private, fixed-order height-field prism records."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.kernel import emit_sphere_convex, execute_ops
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.static import feature_tables
from neuron_sim.contact.core.mesh import _hull
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding


class PrismContacts(NamedTuple):
    prism_id: _conv.Tile
    valid: _conv.Tile
    dist: _conv.Tile
    pos: _conv.Tile
    frame: _conv.Tile


BINDING = Binding('_hfield_sphere_pair', ('hfield_pos', 'hfield_mat', 'sphere_pos'), PrismContacts._fields)
_FACES = ((3, 4, 5), (2, 1, 0), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))


def _vertices(field, ids):
    size = np.asarray(field.hfield_size, np.float32)
    heights = np.asarray(field.hfield_data, np.float32) * size[2]
    nrow, ncol = heights.shape
    step = 2 * size[:2] / np.array([ncol - 1, nrow - 1], np.float32)
    row, col = divmod(ids // 2, ncol - 1)
    tri = ids % 2
    cols = np.stack((col, col + tri, col + 1), axis=1)
    rows = np.stack((row + 1 - tri, row, row + 1), axis=1)
    verts = np.empty((len(ids), 6, 3), np.float32)
    verts[:, :3, :2] = np.stack((cols, rows), axis=-1).astype(np.float32) * step - size[:2]
    verts[:, 3:, :2] = verts[:, :3, :2]
    verts[:, :3, 2], verts[:, 3:, 2] = -size[3], heights[rows, cols]
    return verts


def emit(cx, hfield, hfield_pos, hfield_mat, sphere_pos, radius, margin=0.):
    """Borrow singleton pose rows, return five owned [P,G,prism,width] tiles."""
    nrow, ncol = hfield.hfield_data.shape
    count = 2 * (nrow - 1) * (ncol - 1)
    records = PrismContacts(*(cx.temp(count, width, dtype) for width, dtype in
                              ((1, nl.int32), (1, nl.int32), (1, nl.float32), (3, nl.float32), (9, nl.float32))))
    work = _convex._Work(cx)

    def constant(value, dtype=nl.float32):
        value = np.ascontiguousarray(value, dtype)
        tile = work.temp(*value.shape, dtype)
        cx.ops.append(('hull_constant', tile.ref(), value, None))
        cx.instructions['DMA'] += 1
        return tile

    def columns(values):
        return tuple(constant(plane) for plane in np.stack(values, axis=1))

    local = work.own(_math.emit_mat_t_vec(cx, hfield_mat, work.op('sub', sphere_pos, hfield_pos)))
    extent = float(np.float32(radius) + np.float32(margin))
    lower, upper = work.op('offset', local, -extent), work.op('offset', local, extent)
    batch = max(1, 32 // cx.G)
    for first in range(0, count, batch):
        ids = np.arange(first, min(count, first + batch), dtype=np.int32)
        length = len(ids)
        verts = _vertices(hfield, ids)
        norms, anchors, sides, starts, dirs = zip(*(feature_tables(_hull(prism, _FACES)) for prism in verts),
                                                   strict=True)
        bounds = [(columns(points), columns(vectors)) for points, vectors in
                  (zip(*side, strict=True) for side in zip(*sides, strict=True))]
        sphere, origin, rotation = (work.expand(tile, (length, tile.shape[1])) for tile in
                                    (sphere_pos, hfield_pos, hfield_mat))
        gap, point, inward = emit_sphere_convex(cx, sphere, work.op('fill', sphere.cols(0), float(radius)),
                                                origin, rotation, columns(norms), columns(anchors), bounds,
                                                columns(starts), columns(dirs),
                                                constant(np.ones((length, 5))), constant(np.ones((length, 9))))
        valid = work.op('lt', gap, float(margin))
        for axis in range(3):
            low = constant(verts[:, :, axis].min(axis=1, keepdims=True))
            high = constant(verts[:, :, axis].max(axis=1, keepdims=True))
            for outside in (work.op('greater', lower.cols(axis), high), work.op('greater', low, upper.cols(axis))):
                valid = work.op('mul', valid, work.op('lt', outside, 1.))
        for dest, src in zip(records[:4], (constant(ids[:, None], nl.int32), valid, gap, point), strict=True):
            cx.issue('copy', dest.rows(first, length), src)
        _frame(cx, work.op('neg', inward), records.frame.rows(first, length))
        for tile in (gap, point, inward):
            cx.release(tile)
        work.keep(lower, upper)
    work.keep()
    return records


def build(hfield, radius, margin=0., G=1):
    """Standalone private probe; fused callers use emit and execute_ops directly."""
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (3, 9, 3)]
    outputs = tuple(tile.slot for tile in emit(cx, hfield, *inputs, radius, margin))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def probe(origin, rotation, sphere):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, arg in enumerate((origin, rotation, sphere)):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, probe, shapes[:3])
