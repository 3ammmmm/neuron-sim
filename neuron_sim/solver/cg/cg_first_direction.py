# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: apply selection to gradients.
"""First CG search column from resident candidate gradients (no CG update)."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg import cg_precondition_gradient as _cg_precondition_gradient
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.cg.cg_start_select import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_first_direction",
    summary="First CG search column from the selected start gradient.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_first_direction', ('grad_warm', 'grad_smooth', 'use_warm', 'qLD', 'qLDiagInv'),
                  ('grad', 'search'))


def emit(cx, grad_warm, grad_smooth, use_warm, qLD, qLDiagInv):
    """Borrow inputs; return owned (grad, search). use_warm is a float32 0/1 bit."""
    column = (cx.model.nv, 1)
    if (grad_warm.shape != column or grad_smooth.shape != column or use_warm.shape != (1, 1)
            or qLD.shape != (cx.model.nC, 1) or qLDiagInv.shape != column):
        raise ValueError('expected candidate columns, a scalar selection bit and CSR mass factors')
    grad = cx.temp(*column)
    if not cx.model.nv:
        return grad, cx.temp(*column)
    cx.issue('copy', grad, grad_smooth)
    cx.ops.append(('cg_copy_if', grad.ref(), grad_warm.ref(), use_warm.ref()))
    cx.instructions['Vector'] += 1
    search = _cg_precondition_gradient.emit(cx, qLD, qLDiagInv, grad)
    cx.issue('neg', search, search)
    return grad, search


def build(m, G=1):
    cx = _conv.Context(G)
    cx.model = m
    inputs = [cx.temp(rows, 1) for rows in (m.nv, m.nv, 1, m.nC, m.nv)]
    destinations = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(destinations)

    @nki.jit
    def kernel(grad_warm, grad_smooth, use_warm, qLD, qLDiagInv):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((grad_warm, grad_smooth, use_warm, qLD, qLDiagInv)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in destinations:
            output = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
