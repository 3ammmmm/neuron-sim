"""Commit a CG step and project the row forces retained at that point."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_advance_trial as _cg_advance_trial, cg_commit_row_force as _cg_commit_row_force
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.core import solver_final_constraint_force as _solver_final_constraint_force
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_commit_force",
    summary="Accepted CG acceleration and the generalized constraint force of the row forces retained there.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_commit_force', ('qacc', 'search', 'alpha', 'current_force', 'candidate_force',
                                      'efc_active', 'efc_J'), ('qacc', 'qfrc_constraint'))


def emit(cx, qacc, search, alpha, current_force, candidate_force, efc_active, efc_J):
    """Borrow resident inputs; candidate_force is evaluated at the proposed positive step."""
    if qacc.shape != search.shape or qacc.shape != (efc_J.shape[1], 1):
        raise ValueError('expected acceleration and direction columns matching the Jacobian')
    accepted = _cg_advance_trial._advance(cx, qacc, search, alpha)
    retained = _cg_commit_row_force.emit(cx, alpha, current_force, candidate_force)
    generalized = _solver_final_constraint_force.emit(cx, retained, efc_active, efc_J)
    cx.release(retained)
    return accepted, generalized


def execute_ops(slots, ops, lower=_conv.execute_ops):
    def lower_force(storage, stream):
        _cg_commit_row_force.execute_ops(storage, stream, lower)

    _matvec.execute_ops(slots, ops, lower_force)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    dofs = model.nv
    rows = make_constraint_layout(model).nefc_max if dofs else 0
    fields = [cx.temp(size, 1) for size in (dofs, dofs, 1, rows, rows)]
    fields.extend((cx.temp(rows, 1, nl.int32), cx.temp(rows, dofs)))
    outputs = tuple(tile.slot for tile in emit(cx, *fields))
    sources = tuple(tile.slot for tile in fields if dofs and all(tile.shape))
    if not dofs:
        empty = cx.temp(1, 1)
        cx.issue('fill', empty, empty, 0.)
        outputs = (empty.slot,)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    peak = cx.peak
    cx.instructions['DMA'] += len(sources) + len(outputs)

    @nki.jit
    def kernel(qacc=None, search=None, alpha=None, current_force=None, candidate_force=None, efc_active=None,
               efc_J=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (qacc, search, alpha, current_force, candidate_force, efc_active, efc_J)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for index in sources:
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    dtypes = (np.float32,) * 5 + (np.int32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        tuple(shapes[index] for index in sources), tuple(dtypes[index] for index in sources),
                        tuple(BINDING.reads[index] for index in sources), BINDING.writes if dofs else ('_empty',))
