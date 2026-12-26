"""Arbitrate one capsule against the retained winner for one pixel."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.types import Binding, GeomType

OPERATOR = Operator(
    name="raster_capsule_pixel",
    summary="Arbitrate one world-space pixel ray against a posed capsule and keep the nearer hit.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_raster_capsule_pixel',
                  ('ray_pnt', 'ray_vec', 'geom_xpos', 'geom_xmat', 'prior_geomid', 'prior_depth'),
                  ('raster_geomid', 'raster_depth'))


def _rotate_to_rows(cx, rotation, vector):
    local = _math.emit_mat_t_vec(cx, rotation, vector)
    rows = cx.temp(3, 1)
    for axis in range(3):
        cx.issue('copy', rows.rows(axis, 1), local.cols(axis))
    cx.release(local)
    return rows


def emit(cx, ray_pnt, ray_vec, geom_xpos, geom_xmat, prior_geomid, prior_depth, *, capsule_id, size):
    """Borrow a world-space axial ray and pose; return owned (int32 ID, depth).

    ray_vec is the world rotation of (x, y, -1), not a unit vector. Pass
    (-1, -1.) for an empty pixel. Equal depths retain the existing winner.
    """
    delta = cx.binary('sub', ray_pnt, geom_xpos)
    point = _rotate_to_rows(cx, geom_xmat, delta)
    cx.release(delta)
    direction = _rotate_to_rows(cx, geom_xmat, ray_vec)
    hit, root = _ray_prim.emit_ray_capsule_hit(cx, point, direction, (size,))
    cx.release(point)
    cx.release(direction)

    present = cx.binary('ge', prior_geomid, 0)
    nearer = cx.binary('greater', prior_depth, root)
    choose = cx.select(present, nearer, 1.)
    cx.release(present)
    cx.release(nearer)
    cx.issue('mul', choose, choose, hit)
    cx.release(hit)
    depth = cx.select(choose, root, prior_depth)
    cx.release(root)
    geomid = cx.temp(1, 1, nl.int32)
    candidate = cx.temp(1, 1, nl.int32)
    cx.issue('fill', candidate, candidate, int(capsule_id))
    cx.issue('copy', geomid, prior_geomid)
    cx.issue('copy_if', geomid, candidate, choose)
    cx.release(candidate)
    cx.release(choose)
    return geomid, depth


def build(m, G=1, *, capsule_id=None):
    """Standalone verification wrapper; the raster caller only needs emit."""
    if capsule_id is None:
        capsule_id = np.flatnonzero(m.geom_type == GeomType.CAPSULE).item()
    if not 0 <= capsule_id < m.ngeom or m.geom_type[capsule_id] != GeomType.CAPSULE:
        raise ValueError('capsule_id must identify a capsule')
    return m.cache((__name__, G, capsule_id), lambda: _build(G, capsule_id, m.geom_size[capsule_id]))


def _build(group, capsule_id, size):
    cx = _conv.Context(group)
    inputs = (cx.temp(1, 3), cx.temp(1, 3), cx.temp(1, 3), cx.temp(1, 9), cx.temp(1, 1, nl.int32), cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, capsule_id=capsule_id, size=size))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(ray_pnt, ray_vec, geom_xpos, geom_xmat, prior_geomid, prior_depth):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((ray_pnt, ray_vec, geom_xpos, geom_xmat, prior_geomid, prior_depth)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.float32,) * 4 + (np.int32, np.float32))
