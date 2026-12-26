# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c.
"""Standalone launch of the signed CG direction update on aligned history columns."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg import cg_next_direction as _cg_next_direction
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_signed_direction",
    summary="Signed CG direction update on aligned history columns, as a standalone launch.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_signed_direction', ('grad', 'gradold', 'Mgrad', 'Mgradold', 'search'), ('next_search',))


def emit(cx, grad, gradold, Mgrad, Mgradold, search):
    """Borrow five resident columns and return an owned direction (including restart)."""
    beta, direction = _cg_next_direction.emit(cx, grad, gradold, Mgrad, Mgradold, search)
    cx.release(beta)
    return direction


def build(m, G=1):
    cx = _conv.Context(G)
    inputs = [cx.temp(m.nv, 1) for _ in BINDING.reads]
    result = emit(cx, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(grad, gradold, Mgrad, Mgradold, search):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((grad, gradold, Mgrad, Mgradold, search)):
            nisa.dma_copy(dst=slots[index], src=source)
        _solver.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
