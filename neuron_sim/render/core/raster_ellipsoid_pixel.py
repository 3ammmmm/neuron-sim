"""Arbitrate one world-space pixel ray against a posed ellipsoid in SBUF."""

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
    name="raster_ellipsoid_pixel",
    summary="Arbitrate one world-space pixel ray against a posed ellipsoid and keep the nearer hit.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_raster_ellipsoid_pixel',
                  ('ray_pnt', 'ray_vec', 'geom_xpos', 'geom_xmat', 'prior_depth', 'prior_geomid'),
                  ('raster_depth', 'raster_geomid'))


def _local_xyz(cx, rotation, vector):
    local = _math.emit_mat_t_vec(cx, rotation, vector)
    xyz = cx.temp(3, 1)
    for axis in range(3):
        cx.issue('copy', xyz.rows(axis, 1), local.cols(axis))
    cx.release(local)
    return xyz


def emit(cx, ray_pnt, ray_vec, geom_xpos, geom_xmat, prior_depth, prior_geomid, *, ellipsoid_id, size):
    """Borrow a world ray (camera z=-1), current pose and incumbent (-1/-1 if absent).

    Static size is the XYZ semiaxis triple; return owned depth and int32 ID tiles.
    """
    relative = cx.binary('sub', ray_pnt, geom_xpos)
    point = _local_xyz(cx, geom_xmat, relative)
    cx.release(relative)
    direction = _local_xyz(cx, geom_xmat, ray_vec)
    hit, distance = _ray_prim.emit_ray_ellipsoid_hit(cx, point, direction, (size,))
    cx.release(direction)
    cx.release(point)

    occupied = cx.binary('ge', prior_geomid, 0)
    nearer = cx.binary('greater', prior_depth, distance)
    choose = cx.select(occupied, nearer, 1.)
    cx.release(occupied)
    cx.release(nearer)
    cx.issue('mul', choose, choose, hit)
    depth = cx.select(choose, distance, prior_depth)
    geomid = cx.temp(1, 1, nl.int32)
    candidate = cx.temp(1, 1, nl.int32)
    cx.issue('fill', candidate, candidate, int(ellipsoid_id))
    cx.issue('copy', geomid, prior_geomid)
    cx.issue('copy_if', geomid, candidate, choose)
    for tile in (candidate, choose, distance, hit):
        cx.release(tile)
    return depth, geomid


def build(m, G=1, *, ellipsoid_id=None):
    if ellipsoid_id is None:
        ellipsoid_id = np.flatnonzero(m.geom_type == GeomType.ELLIPSOID).item()
    if not 0 <= ellipsoid_id < m.ngeom or m.geom_type[ellipsoid_id] != GeomType.ELLIPSOID:
        raise ValueError('ellipsoid_id must identify an ellipsoid')
    return m.cache((__name__, G, ellipsoid_id), lambda: _build(G, ellipsoid_id, m.geom_size[ellipsoid_id]))


def _build(group, ellipsoid_id, size):
    cx = _conv.Context(group)
    inputs = tuple(cx.temp(1, width) for width in (3, 3, 3, 9, 1)) + (cx.temp(1, 1, nl.int32),)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, ellipsoid_id=ellipsoid_id, size=size))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(ray_pnt, ray_vec, geom_xpos, geom_xmat, prior_depth, prior_geomid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((ray_pnt, ray_vec, geom_xpos, geom_xmat, prior_depth, prior_geomid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32,))
