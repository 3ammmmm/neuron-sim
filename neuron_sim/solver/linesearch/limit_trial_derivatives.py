# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch one PrimalSearch limit row; resident tiles and predicated outputs.
"""Directional derivatives of one unilateral row at a trial step."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="limit_trial_derivatives",
    summary="Slope and curvature of one unilateral constraint row at a trial step.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_limit_trial_derivatives', ('Jaref', 'Jv', 'efc_D', 'alpha'), ('slope', 'curvature'))


def emit(cx, Jaref, Jv, efc_D, alpha):
    """Borrow the inputs; return two new tiles for the caller to release."""
    residual = cx.binary('mul', alpha, Jv)
    cx.issue('add', residual, Jaref, residual)
    active = cx.binary('lt', residual, 0.)
    weighted = cx.binary('mul', efc_D, Jv)
    cx.issue('mul', residual, residual, weighted)
    slope = cx.select(active, residual, 0.)
    cx.release(residual)
    cx.issue('mul', weighted, Jv, weighted)
    curvature = cx.select(active, weighted, 0.)
    cx.release(weighted)
    cx.release(active)
    return slope, curvature


def build(m=None, G=1):
    """Wrap the inline primitive in a standalone four-input, two-output kernel."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, 1) for _ in BINDING.reads)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(Jaref, Jv, efc_D, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((Jaref, Jv, efc_D, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
