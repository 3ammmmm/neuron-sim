"""One retained camera-space primitive and one sphere, for a single pixel."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, GeomType

OPERATOR = Operator(
    name="raster_plane_sphere_pixel",
    summary="Resolve one retained camera-space primitive against one sphere for a single pixel.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_raster_plane_sphere_pixel',
                  ('pixel_vec', 'coefficients', 'plane_geomid', 'sphere_pnt', 'sphere_vec'),
                  ('sphere_hit', 'sphere_depth', 'pixel_hit', 'raster_geomid', 'raster_depth'))


def emit(cx, pixel_vec, coefficients, plane_geomid, sphere_pnt, sphere_vec, *, sphere_id, size):
    """Borrow one raster-setup camera slot (1x12), geom ID (-1 absent), and (x,y,-1).

    Sphere rays are the same unnormalised ray in geom coordinates (3x1).
    Return owned scalar tiles; sphere_depth is meaningful only when sphere_hit.
    The comparison is for non-tied candidates; exact ties retain the plane.
    """
    plane_hit = cx.binary('ge', plane_geomid, 0)
    for offset in (0, 3, 6):
        value = _math.emit_dot3(cx, coefficients.cols(offset, 3), pixel_vec)
        valid = cx.binary('ge', value, 0.)
        cx.issue('mul', plane_hit, plane_hit, valid)
        cx.release(valid)
        cx.release(value)
    inverse = _math.emit_dot3(cx, coefficients.cols(9, 3), pixel_vec)
    zero = cx.binary('fill', inverse, 0.)
    forward = cx.binary('greater', inverse, zero)
    cx.issue('mul', plane_hit, plane_hit, forward)
    cx.release(zero)
    cx.release(forward)
    depth = emit_recip_or(cx, inverse, plane_hit, -1.)
    cx.release(inverse)

    sphere_hit, sphere_depth = _ray_prim.emit_ray_sphere_hit(cx, sphere_pnt, sphere_vec, (size,))
    nearer = cx.binary('greater', depth, sphere_depth)
    choose = cx.select(plane_hit, nearer, 1.)
    cx.release(nearer)
    cx.issue('mul', choose, choose, sphere_hit)
    cx.issue('copy_if', depth, sphere_depth, choose)
    geomid = cx.temp(1, 1, nl.int32)
    ball = cx.temp(1, 1, nl.int32)
    cx.issue('fill', ball, ball, int(sphere_id))
    cx.issue('fill', geomid, geomid, -1)
    cx.issue('copy_if', geomid, plane_geomid, plane_hit)
    cx.issue('copy_if', geomid, ball, choose)
    cx.release(ball)
    cx.release(choose)
    cx.release(plane_hit)
    return sphere_hit, sphere_depth, cx.binary('ge', geomid, 0), geomid, depth


def build(m, G=1, *, sphere_id=None):
    """Thin verification wrapper; choose the sphere explicitly for multi-sphere models."""
    if sphere_id is None:
        sphere_id = np.flatnonzero(m.geom_type == GeomType.SPHERE).item()
    if not 0 <= sphere_id < m.ngeom or m.geom_type[sphere_id] != GeomType.SPHERE:
        raise ValueError('sphere_id must identify a sphere')
    return m.cache((__name__, G, sphere_id), lambda: _build(G, sphere_id, m.geom_size[sphere_id]))


def _build(group, sphere_id, size):
    cx = _conv.Context(group)
    inputs = (cx.temp(1, 3), cx.temp(1, 12), cx.temp(1, 1, nl.int32), cx.temp(3, 1), cx.temp(3, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, sphere_id=sphere_id, size=size))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(pixel_vec, coefficients, plane_geomid, sphere_pnt, sphere_vec):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((pixel_vec, coefficients, plane_geomid, sphere_pnt, sphere_vec)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.float32, np.float32, np.int32, np.float32, np.float32))
