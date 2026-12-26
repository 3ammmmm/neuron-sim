"""Rebuild Newton's next Jaref from the acceleration record named by the source index."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_initial_row_residual as _cg_initial_row_residual
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.newton.newton_commit_point import kernel as _newton_commit_point
from neuron_sim.types import Binding

BINDING = Binding('_newton_next_row_residual', ('source_index', 'qacc_records', 'efc_J', 'efc_aref', 'efc_active'),
                  ('Jaref',))


def emit(cx, source_index, qacc_records, efc_J, efc_aref, efc_active):
    """Borrow chronological qacc columns (zero is the start); return one owned row column."""
    if not efc_J.shape[0]:
        return cx.temp(0, 1)
    empty_force = cx.temp(0, 1)
    qacc, force = _newton_commit_point.emit(cx, source_index, [(acc, empty_force) for acc in qacc_records])
    cx.release(empty_force)
    cx.release(force)
    result = _cg_initial_row_residual.emit(cx, qacc, efc_J, efc_aref, efc_active)
    cx.release(qacc)
    return result


def execute_ops(slots, ops):
    _newton_commit_point.execute_ops(slots, ops, _matvec.execute_ops)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    rows, dofs = make_constraint_layout(model).nefc_max, model.nv
    count = max(2, model.opt.ls_iterations)
    index = cx.temp(1, 1, nl.int32)
    bank, jac = cx.temp(count * dofs if rows else 0, 1), cx.temp(rows, dofs)
    aref, active = cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)
    records = [bank.rows(record * dofs, dofs) for record in range(count)] if rows else []
    residual = emit(cx, index, records, jac, aref, active)
    inputs = tuple(tile.slot for tile in (index, bank, jac, aref, active) if all(tile.shape))
    result = residual.slot if rows else index.slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(source_index, qacc_records=None, efc_J=None, efc_aref=None, efc_active=None):
        args = (source_index, qacc_records, efc_J, efc_aref, efc_active)
        slots = [nl.ndarray(shape, types[slot], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for slot, shape in enumerate(shapes)]
        for position, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[position])
        execute_ops(slots, ops)
        out = nl.ndarray(shapes[result], types[result], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[result])
        return out

    dtypes = ('int32', 'float32', 'float32', 'float32', 'int32')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in inputs), tuple(dtypes[slot] for slot in inputs),
                        tuple(BINDING.reads[slot] for slot in inputs), BINDING.writes if rows else ('_empty',))
