# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: select resident forces per environment.
"""Select the retained CG row force from two evaluated points, without moving either point."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.cg.cg_start_select import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_commit_row_force",
    summary="Retained CG row force selected per environment from two evaluated points.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_commit_row_force', ('alpha', 'current_force', 'candidate_force'), ('efc_force',))


def emit(cx, alpha, current, candidate):
    """Borrow a nonnegative step and two force columns; return a new caller-owned column."""
    if alpha.shape != (1, 1) or current.shape != candidate.shape or current.shape[1] != 1:
        raise ValueError('expected one step per environment and matching row force columns')
    result = cx.temp(*current.shape)
    if current.shape[0]:
        keep = cx.binary('le', alpha, 0.)
        cx.issue('copy', result, candidate)
        cx.ops.append(('cg_copy_if', result.ref(), current.ref(), keep.ref()))
        cx.instructions['Vector'] += 1
        cx.release(keep)
    return result


def build(m, G=1):
    cx = _conv.Context(G)
    rows = make_constraint_layout(m).nefc_max
    inputs = [cx.temp(count, 1) for count in (1, rows, rows)]
    result = emit(cx, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(alpha, current_force, candidate_force):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((alpha, current_force, candidate_force)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        force = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=force, src=slots[result])
        return force

    cx.instructions['DMA'] += 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:3])
