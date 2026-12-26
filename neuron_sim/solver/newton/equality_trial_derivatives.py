# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate PrimalSearch equality derivatives.
"""Directional derivatives of an assembled equality row, without a row reduction."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="equality_trial_derivatives",
    summary="Line-search slope and curvature of assembled equality rows at a trial step.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_equality_trial_derivatives', ('Jaref', 'Jv', 'efc_D', 'alpha'), ('slope', 'curvature'))


def emit(cx, Jaref, Jv, efc_D, alpha):
    """Borrow inputs; return two caller-owned tiles. Alpha may be shared across rows."""
    slope = cx.binary('mul', efc_D, Jaref)
    cx.issue('mul', slope, slope, Jv)
    curvature = cx.binary('mul', Jv, efc_D)
    cx.issue('mul', curvature, curvature, Jv)
    correction = cx.binary('mul' if curvature.shape == alpha.shape else 'mul_rows', curvature, alpha)
    cx.issue('add', slope, slope, correction)
    cx.release(correction)
    return slope, curvature


def build(m=None, G=1):
    """Single-row tensor-port wrapper for standalone compilation and simulation."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, 1) for _ in BINDING.reads]
    slope, curvature = emit(cx, *inputs)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    slope_slot, curvature_slot = slope.slot, curvature.slot
    cx.instructions['DMA'] += len(inputs) + 2

    @nki.jit
    def kernel(Jaref, Jv, efc_D, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((Jaref, Jv, efc_D, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        slope_out = nl.ndarray(shapes[slope_slot], nl.float32, buffer=nl.shared_hbm)
        curvature_out = nl.ndarray(shapes[curvature_slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=slope_out, src=slots[slope_slot])
        nisa.dma_copy(dst=curvature_out, src=slots[curvature_slot])
        return slope_out, curvature_out

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
