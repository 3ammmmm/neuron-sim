"""Pixel-parallel depth reduction over one retained planar tile (no overflow replay)."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_render import BIN_CAPACITY, TILE_COLS, TILE_ROWS
from neuron_sim.runtime import conv as _conv
from neuron_sim.render.core.raster_setup import kernel as _raster_setup
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="raster_planar_tile_depth",
    summary="Pixel-parallel nearest-depth reduction over one retained planar raster tile.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_raster_planar_tile_depth', ('indices', 'coefficients', 'length', 'pixel_xy'),
                  ('pixel_hit', 'axial_depth', 'primitive_id'))


def _evaluate(cx, triple, xy):
    value = cx.binary('mul_rows', xy.cols(0), triple.cols(0))
    other = cx.binary('mul_rows', xy.cols(1), triple.cols(1))
    cx.issue('add', value, value, other)
    _raster_setup._broadcast(cx, other, triple.cols(2))
    cx.issue('sub', value, value, other)
    cx.release(other)
    return value


def emit(cx, indices, coefficients, length, pixel_xy):
    """Borrow matching raster-setup camera-slot views and unnormalised (x,y,-1) rays.

    Rows may be trimmed to a static upper bound on bucket length. Outputs
    are owned tiles in pixel order; IDs are original primitive IDs, not slots.
    Equal positive inverse depths prefer the lower ID. Ignore padded pixels.
    """
    count = pixel_xy.shape[0]
    best = cx.temp(count, 1)
    winner = cx.temp(count, 1, nl.int32)
    cx.issue('fill', best, best, 0.)
    cx.issue('fill', winner, winner, -1)
    for slot in range(indices.shape[0]):
        live = cx.binary('ge', length, slot + 1)
        valid = cx.temp(count, 1)
        _raster_setup._broadcast(cx, valid, live)
        cx.release(live)
        coef = coefficients.rows(slot, 1)
        for offset in (0, 3, 6):
            edge = _evaluate(cx, coef.cols(offset, 3), pixel_xy)
            cx.issue('ge', edge, edge, 0.)
            cx.issue('mul', valid, valid, edge)
            cx.release(edge)
        inverse = _evaluate(cx, coef.cols(9, 3), pixel_xy)
        forward = cx.binary('neg', inverse)
        cx.issue('lt', forward, forward, 0.)
        cx.issue('mul', valid, valid, forward)
        cx.release(forward)
        candidate = cx.temp(count, 1, nl.int32)
        _raster_setup._broadcast(cx, candidate, indices.rows(slot, 1))
        nearer = cx.binary('greater', inverse, best)
        not_farther = cx.binary('greater', best, inverse)
        cx.issue('lt', not_farther, not_farther, 1.)
        lower_id = cx.binary('greater', winner, candidate)
        choose = cx.select(lower_id, not_farther, nearer)
        cx.issue('mul', choose, choose, valid)
        cx.issue('copy_if', best, inverse, choose)
        cx.issue('copy_if', winner, candidate, choose)
        for temporary in (valid, inverse, candidate, nearer, not_farther, lower_id, choose):
            cx.release(temporary)
    hit = cx.temp(count, 1, nl.int32)
    cx.issue('ge', hit, winner, 0)
    depth = emit_recip_or(cx, best, hit, -1.)
    cx.release(best)
    return hit, depth, winner


def build(m, G=1):
    """Standalone verifier of the SBUF consumer, with physical raster-setup inputs."""
    mesh = make_render_mesh(m)
    slots = min(BIN_CAPACITY, mesh.ntri + len(mesh.plane_geom))
    return m.cache((__name__, G), lambda: _build(G, slots))


def _build(group, limit):
    cx = _conv.Context(group)
    inputs = (cx.temp(BIN_CAPACITY, 1, nl.int32), cx.temp(BIN_CAPACITY, 12), cx.temp(1, 1, nl.int32),
              cx.temp(TILE_ROWS * TILE_COLS, 2))
    outputs = tuple(field.slot for field in emit(cx, inputs[0].rows(0, limit), inputs[1].rows(0, limit), *inputs[2:]))
    shapes, dtypes, ops = cx.shapes, cx.dtypes, cx.ops
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(indices, coefficients, length, pixel_xy):
        buffers = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((indices, coefficients, length, pixel_xy)):
            nisa.dma_copy(dst=buffers[index], src=field)
        _raster_setup.execute_ops(buffers, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=buffers[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.int32, np.float32, np.int32, np.float32))
