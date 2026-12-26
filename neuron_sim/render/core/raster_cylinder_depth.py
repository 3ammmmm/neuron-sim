"""One camera ray, one posed cylinder, and one retained camera-space primitive."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, GeomType

OPERATOR = Operator(
    name="raster_cylinder_depth",
    summary="Arbitrate one camera ray between a posed cylinder and a retained camera-space primitive.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_raster_cylinder_depth',
                  ('pixel_vec', 'cam_xpos', 'cam_xmat', 'geom_xpos', 'geom_xmat', 'coefficients', 'plane_geomid'),
                  ('raster_geomid', 'raster_depth'))


def _local_xyz(cx, rotation, world):
    local = _math.emit_mat_t_vec(cx, rotation, world)
    xyz = cx.temp(3, 1)
    for axis in range(3):
        cx.issue('copy', xyz.rows(axis, 1), local.cols(axis))
    cx.release(local)
    return xyz


def emit(cx, pixel_vec, cam_xpos, cam_xmat, geom_xpos, geom_xmat, coefficients, plane_geomid, *, cylinder_id, size):
    """Borrow poses, an unnormalized (x,y,-1) ray and a retained primitive slot. Return ID and axial depth."""
    offset = cx.binary('sub', cam_xpos, geom_xpos)
    pnt = _local_xyz(cx, geom_xmat, offset)
    cx.release(offset)
    world = _math.emit_mat_vec(cx, cam_xmat, pixel_vec)
    vec = _local_xyz(cx, geom_xmat, world)
    cx.release(world)
    hit, root = _ray_extra.emit_ray_cylinder_hit(cx, pnt, vec, (size,))
    cx.release(pnt)
    cx.release(vec)

    covered = cx.binary('ge', plane_geomid, 0)
    for start in (0, 3, 6):
        edge = _math.emit_dot3(cx, coefficients.cols(start, 3), pixel_vec)
        inside = cx.binary('ge', edge, 0.)
        cx.issue('mul', covered, covered, inside)
        cx.release(inside)
        cx.release(edge)
    inverse = _math.emit_dot3(cx, coefficients.cols(9, 3), pixel_vec)
    zero = cx.binary('fill', inverse, 0.)
    forward = cx.binary('greater', inverse, zero)
    cx.issue('mul', covered, covered, forward)
    cx.release(zero)
    cx.release(forward)
    depth = emit_recip_or(cx, inverse, covered, -1.)
    cx.release(inverse)

    nearer = cx.binary('greater', depth, root)
    choose = cx.select(covered, nearer, 1.)
    cx.issue('mul', choose, choose, hit)
    cx.issue('copy_if', depth, root, choose)
    geomid = cx.temp(1, 1, nl.int32)
    cx.issue('fill', geomid, geomid, -1)
    cx.issue('copy_if', geomid, plane_geomid, covered)
    cylinder = cx.temp(1, 1, nl.int32)
    cx.issue('fill', cylinder, cylinder, int(cylinder_id))
    cx.issue('copy_if', geomid, cylinder, choose)
    for tile in (nearer, hit, root, covered, choose, cylinder):
        cx.release(tile)
    return geomid, depth


def build(m, G=1, *, cylinder_id=None):
    if cylinder_id is None:
        cylinder_id = np.flatnonzero(m.geom_type == GeomType.CYLINDER).item()
    if not 0 <= cylinder_id < m.ngeom or m.geom_type[cylinder_id] != GeomType.CYLINDER:
        raise ValueError('cylinder_id must identify a cylinder')
    return m.cache((__name__, G, cylinder_id), lambda: _build(G, cylinder_id, m.geom_size[cylinder_id]))


def _build(group, cylinder_id, size):
    cx = _conv.Context(group)
    inputs = [cx.temp(1, width) for width in (3, 3, 9, 3, 9, 12)] + [cx.temp(1, 1, nl.int32)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, cylinder_id=cylinder_id, size=size))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(pixel_vec, cam_xpos, cam_xmat, geom_xpos, geom_xmat, coefficients, plane_geomid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        fields = (pixel_vec, cam_xpos, cam_xmat, geom_xpos, geom_xmat, coefficients, plane_geomid)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _ray_extra.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.float32,) * 6 + (np.int32,))
