# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched Jv with padded rows; resident masked matvec.
"""Row-space direction for the line search; lower with _matvec.execute_ops."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="linesearch_row_rate",
    summary="Row-space rate of the constraint residual along the search direction, zero in inactive rows.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_linesearch_row_rate', ('efc_J', 'efc_active', 'search'), ('Jv',))


def emit(cx, efc_J, efc_active, search):
    """Borrow the three inputs; return an owned row column, zero in unassembled slots."""
    if efc_active.shape != (efc_J.shape[0], 1):
        raise ValueError('expected one active flag per Jacobian row')
    product = _matvec.emit_jv(cx, efc_J, search)
    if not product.shape[0]:
        return product
    rate = cx.select(efc_active, product, 0.)
    cx.release(product)
    return rate


def build(m, G=1):
    """Standalone measurement wrapper for models with physical row and DOF ports."""
    rows, dofs = make_constraint_layout(m).nefc_max, m.nv
    if not rows or not dofs:
        raise ValueError('standalone measurement requires nonempty tensor ports')
    cx = _conv.Context(G)
    inputs = cx.temp(rows, dofs), cx.temp(rows, 1, nl.int32), cx.temp(dofs, 1)
    result = emit(cx, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(efc_J, efc_active, search):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((efc_J, efc_active, search)):
            nisa.dma_copy(dst=slots[index], src=source)
        _matvec.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] += 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:3], (np.float32, np.int32, np.float32))
