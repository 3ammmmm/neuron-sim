# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched witnesses; masked simplex and hull.
"""Zero-margin capsule/ellipsoid record when the axis segment is exterior.

In ellipsoid coordinates let q(t) be a point on the capsule axis and a the
semiaxes. For a positive Lagrange multiplier L the ellipsoid witness is
a²*q/(a²+L), and the segment minimizer t is a clamped weighted projection.
At the closest pair, |a*q/(a²+L)|² = 1. This quantity decreases with L
(it is the derivative of the concave dual, plus one). The upper bracket
sum(a*(abs(origin)+half*abs(axis))) bounds |a*q(t)| for every allowed t.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.convex_ccd.convex.kernel import _Work, execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_ellipsoid_shallow",
    summary="Shallow capsule-ellipsoid contact record when the capsule axis stays outside.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_capsule_ellipsoid_shallow', ('cap_pos', 'cap_mat', 'cap_size', 'ell_pos', 'ell_mat', 'ell_size'),
                  ('valid', 'dist', 'pos', 'frame'))


def _axis_point(work, origin, axis, half, squares, multiplier):
    """Minimize sum((origin + t*axis)^2 / (squares + multiplier)) on the segment."""
    cx = work.cx
    inverse = work.own(emit_recip(cx, work.op('add', squares, multiplier)))
    weighted = work.op('mul', axis, inverse)
    curvature = work.own(_math.emit_dot3(cx, weighted, axis))
    slope = work.own(_math.emit_dot3(cx, weighted, origin))
    along = work.op('mul', work.op('neg', slope), work.own(emit_recip(cx, curvature)))
    lower = work.op('neg', half)
    along = work.choose(work.op('greater', along, half), half, along)
    along = work.choose(work.op('greater', lower, along), lower, along)
    point = work.own(_math.emit_scale_add(cx, origin, along, axis))
    return along, work.op('mul', point, inverse)


def emit(cx, cap_pos, cap_mat, cap_size, ell_pos, ell_mat, ell_size):
    """Borrow one pair; return owned validity, signed distance, midpoint and row frame."""
    work = _Work(cx)
    cap_axis = work.own(_column(cx, cap_mat, 2))
    origin = work.own(_math.emit_mat_t_vec(cx, ell_mat, work.op('sub', cap_pos, ell_pos)))
    axis = work.own(_math.emit_mat_t_vec(cx, ell_mat, cap_axis))
    half = cap_size.cols(1)
    squares = work.op('mul', ell_size, ell_size)
    extent = work.op('add', work.op('abs', origin), work.op('mul', half, work.op('abs', axis)))
    upper = work.own(_math.emit_dot3(cx, ell_size, extent))
    lower = work.op('fill', upper, 0.)
    for _ in range(20):
        step = _Work(cx)
        middle = step.op('scale', step.op('add', lower, upper), .5)
        _, weighted = _axis_point(step, origin, axis, half, squares, middle)
        surface = step.op('mul', ell_size, weighted)
        norm2 = step.own(_math.emit_dot3(cx, surface, surface))
        outside = step.op('ge', norm2, 1.)
        cx.issue('copy_if', lower, middle, outside)
        cx.issue('copy_if', upper, middle, step.op('le', outside, 0.))
        step.keep()

    along, weighted = _axis_point(work, origin, axis, half, squares, lower)
    axis_point = work.own(_math.emit_scale_add(cx, cap_pos, along, cap_axis))
    delta = work.own(_math.emit_mat_vec(cx, ell_mat, work.op('mul', work.op('neg', lower), weighted)))
    normal, length = (work.own(tile) for tile in emit_normalize3(cx, delta))
    dist = work.op('sub', length, cap_size.cols(0))
    valid = work.op('mul', work.op('lt', dist, 0.), work.op('greater', lower, work.op('fill', lower, 0.)))
    shift = work.op('scale', work.op('add', length, cap_size.cols(0)), .5)
    pos = work.own(_math.emit_scale_add(cx, axis_point, shift, normal))
    frame = work.own(_frame(cx, normal))
    outputs = (valid, *(work.choose(valid, field, 0.) for field in (dist, pos, frame)))
    work.keep(*outputs)
    return outputs


def build(m=None, G=1):
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (3, 9, 3, 3, 9, 3)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(cap_pos, cap_mat, cap_size, ell_pos, ell_mat, ell_size):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, src in enumerate((cap_pos, cap_mat, cap_size, ell_pos, ell_mat, ell_size)):
            nisa.dma_copy(dst=slots[index], src=src)
        execute_ops(slots, ops)
        result = []
        for slot in outputs:
            dst = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dst, src=slots[slot])
            result.append(dst)
        return tuple(result)

    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
