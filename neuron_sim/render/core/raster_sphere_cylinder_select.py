"""Nearest curved hit on one unnormalised world-space pixel ray per lane."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.render.core.ray import kernel as ray
from neuron_sim.types import Binding, GeomType

OPERATOR = Operator(
    name="raster_sphere_cylinder_select",
    summary="Select the nearest sphere or cylinder hit on one world-space pixel ray per lane.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_raster_sphere_cylinder_select', ('ray_pnt', 'ray_vec', 'geom_xpos', 'geom_xmat'),
                  ('raster_depth', 'raster_geomid'))


def emit(cx, ray_pnt, ray_vec, geom_xpos, geom_xmat, *, sphere, cylinder):
    """Borrow pose rows (sphere, cylinder) and static (ID, size, bounding radius) triples.

    ray_vec is the world rotation of (x, y, -1). Return owned depth and int32
    ID tiles; (-1, -1) means neither geom hit. Equal roots prefer the lower ID.
    """
    depth = cx.temp(1, 1)
    geomid = cx.temp(1, 1, nl.int32)
    cx.issue('fill', depth, depth, -1.)
    cx.issue('fill', geomid, geomid, -1)
    shapes = ((sphere, 0, _ray_prim.emit_ray_sphere_hit), (cylinder, 1, _ray_extra.emit_ray_cylinder_hit))
    for (gid, size, radius), row, intersect in sorted(shapes, key=lambda entry: entry[0][0]):
        work = _ray_extra._Math(cx)
        point, direction = ray._local(work, (row,), geom_xpos, geom_xmat, ray_pnt, ray_vec)
        shift = ray._shift(work, point, direction, (radius,))
        work.finish(point, direction, shift)
        hit, root = intersect(cx, point, direction, (size,))
        distance = cx.binary('add', root, shift)
        for tile in (point, direction, shift, root):
            cx.release(tile)
        occupied = work.op('ge', depth, 0.)
        nearer = work.op('greater', depth, distance)
        choose = work.all(hit, work.select(occupied, nearer, 1.))
        owner = work.keep(cx.temp(1, 1, nl.int32))
        cx.issue('fill', owner, owner, int(gid))
        cx.issue('copy_if', depth, distance, choose)
        cx.issue('copy_if', geomid, owner, choose)
        work.finish()
        cx.release(hit)
        cx.release(distance)
    return depth, geomid


def build(m, G=1, *, sphere_id=None, cylinder_id=None):
    def primitive(gid, kind):
        if gid is None:
            gid = np.flatnonzero(m.geom_type == kind).item()
        if not 0 <= gid < m.ngeom or m.geom_type[gid] != kind:
            raise ValueError(f'expected {kind.name} at geometry {gid}')
        return gid, m.geom_size[gid], m.geom_rbound[gid]

    sphere = primitive(sphere_id, GeomType.SPHERE)
    cylinder = primitive(cylinder_id, GeomType.CYLINDER)
    return m.cache((__name__, G, sphere[0], cylinder[0]), lambda: _build(G, sphere, cylinder))


def _build(group, sphere, cylinder):
    cx = _conv.Context(group)
    inputs = (cx.temp(1, 3), cx.temp(1, 3), cx.temp(2, 3), cx.temp(2, 9))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, sphere=sphere, cylinder=cylinder))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(ray_pnt, ray_vec, geom_xpos, geom_xmat):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((ray_pnt, ray_vec, geom_xpos, geom_xmat)):
            nisa.dma_copy(dst=slots[index], src=field)
        _ray_extra.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * len(inputs))
