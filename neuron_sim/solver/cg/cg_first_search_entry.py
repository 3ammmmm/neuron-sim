# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched mass solve and padded Jv. fuse selection, sparse solve and row product.
"""Build the first CG search from unselected solver inputs, without stepping."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.cg.cg_first_search_input import kernel as _cg_first_search_input
from neuron_sim.solver.cg import cg_initial_row_residual as _cg_initial_row_residual, cg_start_select as _cg_start_select
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding, DisableBit

OPERATOR = Operator(
    name="cg_first_search_entry",
    summary="First CG search direction, row residual and row rate from unselected solver inputs.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_first_search_entry',
                  ('qacc_warmstart', 'qacc_smooth', 'M', 'qfrc_smooth', 'efc_J', 'efc_aref', 'efc_D',
                   'efc_active', 'efc_frictionloss', 'contact_friction', 'qLD', 'qLDiagInv'),
                  ('qacc', 'Jaref', 'search', 'Jv'))


def _candidate(cx, fields, candidate):
    state = _solver.emit_init_context(cx, cx.model, dict(fields, qacc=candidate))
    cost = state.pop('cost')
    grad = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, state['qfrc_constraint'])
    for tile in state.values():
        cx.release(tile)
    return cost, grad


def emit(cx, fields):
    """Borrow resident inputs; return owned acceleration, residual, search and row rate."""
    active, jac = fields['efc_active'], fields['efc_J']
    smooth = fields['qacc_smooth']
    smooth_cost, smooth_grad = _candidate(cx, fields, smooth)
    owned = [smooth_cost, smooth_grad]
    if active.shape[0] and not cx.model.opt.disableflags & DisableBit.WARMSTART:
        warm = fields['qacc_warmstart']
        warm_cost, warm_grad = _candidate(cx, fields, warm)
        enabled = _solver._sum(cx, active)
        left, right = cx.select(enabled, warm_cost, 1.), cx.select(enabled, smooth_cost, 0.)
        owned.extend((warm_cost, warm_grad, enabled, left, right))
    else:
        warm, warm_grad, left, right = smooth, smooth_grad, smooth_cost, smooth_cost
    qacc, grad, search, rate = _cg_first_search_input.emit(
        cx, warm, smooth, left, right, warm_grad, smooth_grad, fields['qLD'], fields['qLDiagInv'], jac, active)
    for tile in [grad, *owned]:
        cx.release(tile)
    jar = _cg_initial_row_residual.emit(cx, qacc, jac, fields['efc_aref'], active)
    return qacc, jar, search, rate


def execute_ops(slots, ops):
    _cg_start_select.execute_ops(slots, ops, _solver.execute_ops)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows = make_constraint_layout(model).nefc_max
    dof, row, mass = (model.nv, 1), (rows, 1), (model.nC, 1)
    sizes = (dof, dof, mass, dof, (rows, model.nv), row, row, row, row,
             (len(make_contact_layout(model).contact_dim), 5), mass, dof)
    cx = _conv.Context(group)
    cx.model = model
    fields = {name: cx.temp(*size, nl.int32 if name == 'efc_active' else nl.float32)
              for name, size in zip(BINDING.reads, sizes, strict=True)}
    results = emit(cx, fields)
    sources = {name: tile.slot for name, tile in fields.items() if all(tile.shape)}
    outputs = {name: tile.slot for name, tile in zip(BINDING.writes, results, strict=True) if all(tile.shape)}
    indices, targets = tuple(sources.values()), tuple(outputs.values())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(indices) + len(targets)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(indices):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        result = []
        for index in targets:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple(shapes[index] for index in indices), tuple(types[index] for index in indices),
                        tuple(sources), tuple(outputs))
