# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate per-environment selection. select resident direction columns.
"""Select one CG direction in the caller's instruction stream."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg import cg_next_direction as _cg_next_direction, cg_start_select as _cg_start_select
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_direction_choice",
    summary="Next CG direction chosen per environment between the steepest restart and the ordinary candidate.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_direction_choice', ('dy', 'grad', 'gradold', 'Mgrad', 'Mgradold', 'search'), ('next_search',))


def emit(cx, restart, Mgrad, ordinary_search):
    """Borrow a per-environment predicate and two columns; return an owned direction."""
    if restart.shape != (1, 1) or Mgrad.shape[1] != 1 or ordinary_search.shape != Mgrad.shape:
        raise ValueError('expected a scalar restart predicate and matching direction columns')
    result = cx.temp(*Mgrad.shape)
    if Mgrad.shape[0]:
        cx.issue('copy', result, ordinary_search)
        steepest = cx.binary('neg', Mgrad)
        cx.ops.append(('cg_copy_if', result.ref(), steepest.ref(), restart.ref()))
        cx.instructions['Vector'] += 1
        cx.release(steepest)
    return result


def execute_ops(slots, ops):
    _cg_start_select.execute_ops(slots, ops, lower=_solver.execute_ops)


def build(m, G=1):
    """Wrap the selector with a caller's curvature test and ordinary candidate."""
    cx = _conv.Context(G)
    dy = cx.temp(1, 1)
    columns = [cx.temp(m.nv, 1) for _ in range(5)]
    beta, ordinary = _cg_next_direction.emit(cx, *columns)
    cx.release(beta)
    restart = cx.binary('lt', dy, 1e-15)
    result = emit(cx, restart, columns[2], ordinary).slot
    cx.release(restart)
    cx.release(ordinary)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(BINDING.reads) + 1

    @nki.jit
    def kernel(dy, grad, gradold, Mgrad, Mgradold, search):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((dy, grad, gradold, Mgrad, Mgradold, search)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(BINDING.reads)])
