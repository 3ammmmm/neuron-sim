"""Initial CG residual on resident rows, before any search step."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_start_select as _cg_start_select
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_initial_row_residual",
    summary="Initial CG residual on resident rows at the selected start.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_initial_row_residual', (*_cg_start_select.BINDING.reads, 'efc_J', 'efc_aref', 'efc_active'),
                  ('Jaref',))


def emit(cx, qacc, efc_J, efc_aref, efc_active):
    """Borrow the selected acceleration and row inputs; return an owned residual column."""
    if efc_aref.shape != (efc_J.shape[0], 1) or efc_active.shape != efc_aref.shape:
        raise ValueError('expected one reference and active flag per Jacobian row')
    product = _matvec.emit_jv(cx, efc_J, qacc)
    if not product.shape[0]:
        return product
    cx.issue('sub', product, product, efc_aref)
    result = cx.select(efc_active, product, 0.)
    cx.release(product)
    return result


def execute_ops(slots, ops):
    _matvec.execute_ops(slots, ops, _cg_start_select.execute_ops)


def build(m, G=1):
    cx = _conv.Context(G)
    rows = make_constraint_layout(m).nefc_max
    candidates = [cx.temp(size, 1) for size in (m.nv, m.nv, 1, 1)]
    jacobian, aref, active = cx.temp(rows, m.nv), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)
    selected = _cg_start_select.emit(cx, *candidates)
    for tile in candidates:
        cx.release(tile)
    result = emit(cx, selected, jacobian, aref, active).slot
    cx.release(selected)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + 1

    @nki.jit
    def kernel(qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth, efc_J, efc_aref, efc_active):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth, efc_J, efc_aref, efc_active)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:count], (np.float32,) * (count - 1) + (np.int32,))
