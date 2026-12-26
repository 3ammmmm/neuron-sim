"""Solver exit: discard stale generalized force only in rowless environments."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="solver_empty_exit",
    summary="Discard the stale generalized constraint force in environments without active rows.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_solver_empty_exit', ('efc_active', 'qfrc_constraint'), ('qfrc_constraint',))


def emit(cx, efc_active, qfrc_constraint):
    """Borrow resident column tiles; return a caller-owned force column."""
    rows, mask_width = efc_active.shape
    dofs, width = qfrc_constraint.shape
    if mask_width != 1 or width != 1:
        raise ValueError('expected row-mask and force columns')
    result = cx.temp(dofs, 1)
    if dofs:
        cx.issue('fill', result, result, 0.)
        if rows:
            active = cx.temp(1, 1, nl.uint32)
            cx.ops.append(('any_row', active.ref(), efc_active.ref(), None))
            cx.ops.append(('keep_force', result.ref(), qfrc_constraint.ref(), active.ref()))
            cx.instructions['Vector'] += 2
            cx.release(active)
    return result


def execute_ops(slots, ops):
    for op, dest, src, mask in ops:
        if op == 'any_row':
            rows = _conv._view(slots, src).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=rows, op=nl.max, axis=(3,),
                               engine=nisa.vector_engine)
        elif op == 'keep_force':
            dst = _conv._view(slots, dest)
            predicate = _conv._view(slots, mask).broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, src), predicate=predicate)
        else:
            _conv.execute_ops(slots, ((op, dest, src, mask),))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows = make_constraint_layout(model).nefc_max if model.nv else 0
    cx = _conv.Context(group)
    mask = cx.temp(rows, 1, nl.int32)
    force = cx.temp(model.nv, 1)
    result = emit(cx, mask, force)
    if not model.nv:
        result = cx.temp(1, 1)
        cx.issue('fill', result, result, 0.)
    dest = result.slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = BINDING.reads if rows else ()
    outputs = BINDING.writes if model.nv else ('_empty',)
    peak = cx.peak
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(efc_active=None, qfrc_constraint=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        if inputs:
            nisa.dma_copy(dst=slots[0], src=efc_active)
            nisa.dma_copy(dst=slots[1], src=qfrc_constraint)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        shapes[:len(inputs)], (np.int32, np.float32)[:len(inputs)], inputs, outputs)
