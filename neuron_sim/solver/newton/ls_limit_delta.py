# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis. resident scalar tiles and predicated copies.
"""Relative cost of one assembled unilateral row at a trial step."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="ls_limit_delta",
    summary="Relative cost of one assembled unilateral row at a trial step.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding("_ls_limit_delta", ("Jaref", "Jv", "efc_D", "alpha"), ("limit_delta",))


def emit(cx, Jaref, Jv, efc_D, alpha):
    """Borrow four resident scalars per environment; return one owned delta tile."""
    step = cx.binary("mul", alpha, Jv)
    end = cx.binary("add", Jaref, step)
    start_active = cx.binary("lt", Jaref, 0.)
    end_active = cx.binary("lt", end, 0.)
    start_neg = cx.select(start_active, Jaref, 0.)
    end_neg = cx.select(end_active, end, 0.)
    cx.release(end)
    cx.issue("mul", start_active, start_active, end_active)
    cx.release(end_active)

    difference = cx.binary("sub", end_neg, start_neg)
    cx.issue("copy_if", difference, step, start_active)
    cx.release(step)
    cx.release(start_active)
    cx.issue("add", end_neg, end_neg, start_neg)
    cx.release(start_neg)
    delta = cx.binary("scale", efc_D, 0.5)
    cx.issue("mul", delta, delta, difference)
    cx.release(difference)
    cx.issue("mul", delta, delta, end_neg)
    cx.release(end_neg)
    return delta


def build(m=None, G=1):
    """Standalone tensor ports for testing the inline primitive (not a solver segment)."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, 1) for _ in BINDING.reads]
    result = emit(cx, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += len(inputs) + 1

    @nki.jit
    def kernel(Jaref, Jv, efc_D, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((Jaref, Jv, efc_D, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
