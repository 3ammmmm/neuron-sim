# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched single-cone derivatives; one resident cone at a supplied step.
"""Inline directional derivatives of one elliptic contact (no Gaussian cost)."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="elliptic_linesearch_derivatives",
    summary="Line-search slope and curvature of one elliptic contact at a supplied trial step.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_elliptic_linesearch_derivatives', ('Jaref', 'Jv', 'friction', 'mu', 'efc_D', 'active', 'alpha'),
                  ('slope', 'curvature'))


def emit(cx, residual, rate, friction, mu, weight, active, alpha):
    """Return owned (slope, curvature) tiles for Jaref + alpha * Jv.

    Borrow normal-first residuals, masked rates, per-row D, tangent
    friction coefficients and scalar mu, normal-row activity and trial step.
    """
    dim = residual.shape[0]
    if dim not in (3, 4, 6) or any(tile.shape != (dim, 1) for tile in (residual, rate, weight)):
        raise ValueError('expected matching single-contact row columns')
    if friction.shape != (dim - 1, 1) or any(tile.shape != (1, 1) for tile in (mu, active, alpha)):
        raise ValueError('expected tangent coefficients and scalar contact parameters')
    scratch = _solver._Scratch(cx)
    op = scratch.op

    def dot(left, right):
        return scratch.keep(_solver._sum(cx, op('mul', left, right)))

    end = op('add', residual, op('mul_rows', rate, alpha))
    tangent = op('mul', friction, end.rows(1, dim - 1))
    speed = op('mul', friction, rate.rows(1, dim - 1))
    squared = dot(tangent, tangent)
    nonzero = op('greater', squared, op('fill', squared, 0.))
    inverse = scratch.keep(prim_rsqrt.emit_rsqrt(cx, scratch.select(nonzero, squared, 1.)))
    length = op('mul', squared, inverse)
    normal = op('mul', mu, end.rows(0, 1))
    gap = op('sub', normal, op('mul', mu, length))
    bottom = op('mul', op('lt', normal, 0.), op('le', op('add', op('mul', mu, normal), length), 0.))
    middle = op('mul', active, op('sub', op('lt', gap, 0.), bottom))
    unit = op('mul_rows', tangent, inverse)
    gap_rate = op('mul', mu, op('sub', rate.rows(0, 1), dot(unit, speed)))
    det = op('fill', mu, 0.)
    for left in range(dim - 1):
        for right in range(left + 1, dim - 1):
            wedge = op('sub', op('mul', unit.rows(left, 1), speed.rows(right, 1)),
                       op('mul', unit.rows(right, 1), speed.rows(left, 1)))
            cx.issue('add', det, det, op('mul', wedge, wedge))
    mu2 = op('mul', mu, mu)
    denom = scratch.select(middle, op('mul', mu2, op('offset', mu2, 1.)), 1.)
    dm = op('mul', weight.rows(0, 1), scratch.keep(prim_recip.emit_recip(cx, denom)))
    first = op('mul', op('mul', dm, gap), gap_rate)
    radial = op('mul', op('mul', op('mul', mu, gap), inverse), det)
    second = op('mul', dm, op('sub', op('mul', gap_rate, gap_rate), radial))
    weighted = op('mul', weight, rate)
    below = op('mul', active, bottom)
    outputs = tuple(cx.binary('add', scratch.select(middle, curved, 0.), scratch.select(below, quadratic, 0.))
                    for curved, quadratic in ((first, dot(weighted, end)), (second, dot(weighted, rate))))
    scratch.close()
    return outputs


def build(m, G=1, *, dim=3):
    """Standalone measurement wrapper; fused callers use emit directly."""
    def create():
        cx = _conv.Context(G)
        inputs = [cx.temp(rows, 1) for rows in (dim, dim, dim - 1, 1, dim, 1, 1)]
        outputs = tuple(tile.slot for tile in emit(cx, *inputs))
        shapes, ops = tuple(cx.shapes), tuple(cx.ops)
        cx.instructions['DMA'] += len(inputs) + len(outputs)

        @nki.jit
        def kernel(residual, rate, friction, mu, weight, active, alpha):
            slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
            for index, source in enumerate((residual, rate, friction, mu, weight, active, alpha)):
                nisa.dma_copy(dst=slots[index], src=source)
            _solver.execute_ops(slots, ops)
            result = []
            for slot in outputs:
                out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=slots[slot])
                result.append(out)
            return tuple(result)

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)])

    return m.cache((__name__, G, dim), create)
