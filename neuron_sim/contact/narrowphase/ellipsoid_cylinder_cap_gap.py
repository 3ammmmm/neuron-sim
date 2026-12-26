# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: normal projection only.
"""NKI port of the ellipsoid cap gap for a specified cap whose support projection is strictly interior."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="ellipsoid_cylinder_cap_gap",
    summary="Signed gap between an ellipsoid and one specified cylinder cap plane.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_ellipsoid_cylinder_cap_gap',
                  ('ell_pos', 'ell_mat', 'ell_size', 'cyl_pos', 'cyl_mat', 'cyl_size', 'cap_sign'),
                  ('valid', 'cand_dist'))


def emit(cx, ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size, cap_sign):
    """Borrow pose/size tiles and ±1 cap sign; return owned validity and *unclamped* gap."""
    normal = cx.temp(*ell_pos.shape)
    for axis in range(3):
        cx.issue('mul', normal.cols(axis), cyl_mat.cols(3 * axis + 2), cap_sign)
    offset = cx.binary('sub', ell_pos, cyl_pos)
    height = _math.emit_dot3(cx, offset, normal)
    cx.release(offset)
    cx.issue('sub', height, height, cyl_size.cols(1))
    local = _math.emit_mat_t_vec(cx, ell_mat, normal)
    cx.release(normal)
    cx.issue('mul', local, local, ell_size)
    square = _math.emit_dot3(cx, local, local)
    cx.release(local)
    inverse = emit_rsqrt(cx, square)
    cx.issue('mul', square, square, inverse)
    cx.release(inverse)
    cx.issue('sub', height, height, square)
    cx.release(square)
    return cx.binary('lt', height, 0.), height


def build(m=None, G=1):
    """Standalone tensor ports; fused callers can use emit without HBM transfers."""
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (3, 9, 3, 3, 9, 3, 1)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size, cap_sign):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size, cap_sign)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            target = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[slot])
            result.append(target)
        return tuple(result)

    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
