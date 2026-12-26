# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: inline tile division.
"""Generate a Newton candidate from the current evaluated trial point."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding('_linesearch_newton_candidate', ('alpha', 'deriv_0', 'deriv_1'), ('candidate',))


def _vector_recip(cx, denominator):
    return cx.binary('recip_exact', denominator)


def emit(cx, alpha, deriv_0, deriv_1):
    """Borrow the trial alpha, slope and already-guarded curvature; return an owned candidate."""
    candidate = prim_recip.emit_div(cx, deriv_0, deriv_1, seed=_vector_recip, steps=0)
    cx.issue('sub', candidate, alpha, candidate)
    return candidate


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, 1) for _ in BINDING.reads)
    result = emit(cx, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(alpha, deriv_0, deriv_1):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((alpha, deriv_0, deriv_1)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
