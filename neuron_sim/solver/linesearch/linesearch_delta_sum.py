# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalSearch/PrimalEval sum; resident masked row reduction.
"""Per-environment relative cost of a single candidate step."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="linesearch_delta_sum",
    summary="Per-environment cost change of one candidate step, mass part plus active constraint rows.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_linesearch_delta_sum', ('mass_delta', 'row_delta', 'efc_active'), ('delta_sum',))


def emit(cx, mass_delta, row_delta, efc_active):
    """Borrow a scalar and two row columns; return an owned scalar. Lower with _solver.execute_ops."""
    if mass_delta.shape != (1, 1) or row_delta.shape != efc_active.shape or row_delta.shape[1] != 1:
        raise ValueError('expected one mass delta and matching row and mask columns')
    if not row_delta.shape[0]:
        return cx.binary('copy', mass_delta)
    masked = cx.select(efc_active, row_delta, 0.)
    total = _solver._sum(cx, masked)
    cx.release(masked)
    cx.issue('add', total, total, mass_delta)
    return total


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(make_constraint_layout(m).nefc_max, G))


def _build(rows, group):
    cx = _conv.Context(group)
    result = emit(cx, cx.temp(1, 1), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    def lower(args):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _solver.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    if rows:
        @nki.jit
        def kernel(mass_delta, row_delta, efc_active):
            return lower((mass_delta, row_delta, efc_active))
    else:
        @nki.jit
        def kernel(mass_delta):
            return lower((mass_delta,))

    names = BINDING.reads if rows else BINDING.reads[:1]
    cx.instructions['DMA'] += len(names) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], (np.float32, np.float32, np.int32)[:len(names)], input_names=names)
