"""Refresh one resident unilateral row from the record adopted at budget exit."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import ls_budget_exit_index as _ls_budget_exit_index
from neuron_sim.solver.newton import newton_limit_curvature as _newton_limit_curvature
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_accepted_limit",
    summary="Residual, activity and curvature of one unilateral row at the record adopted at budget exit.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit_indexed", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_accepted_limit', ('delta_cost', 'slope', 'valid_count', 'residuals', 'efc_active',
                  'efc_D', 'efc_J'), ('accepted_residual', 'active', 'limit_curvature'))
execute_ops = _newton_limit_curvature.execute_ops


def emit_indexed(cx, index, residuals, efc_active, efc_D, efc_J):
    """Borrow a valid zero-based index per lane; return owned residual, state and row Hessian (without M)."""
    records, width = residuals.shape
    if not records or width != 1 or index.shape != (1, 1) or cx.dtypes[index.slot] != nl.int32:
        raise ValueError('expected one int32 index and a nonempty residual column')
    residual = cx.temp(1, 1)
    cx.issue('copy', residual, residuals.rows(0, 1))
    for offset in range(1, records):
        reached = cx.binary('ge', index, offset)
        cx.issue('copy_if', residual, residuals.rows(offset, 1), reached)
        cx.release(reached)
    negative = cx.binary('lt', residual, 0.)
    active = cx.temp(1, 1, nl.int32)
    cx.issue('mul', active, efc_active, negative)
    cx.release(negative)
    return residual, active, _newton_limit_curvature.emit(cx, active, efc_D, efc_J)


def emit(cx, delta_cost, slope, valid_count, residuals, efc_active, efc_D, efc_J):
    """Consume aligned chronological record columns, including the starting point in row zero."""
    if residuals.shape != delta_cost.shape:
        raise ValueError('residual and cost columns must describe the same records')
    index = _ls_budget_exit_index.emit(cx, delta_cost, slope, valid_count)
    outputs = emit_indexed(cx, index, residuals, efc_active, efc_D, efc_J)
    cx.release(index)
    return outputs


def build(m, G=1, *, records=None):
    records = max(2, m.opt.ls_iterations) if records is None else records
    return m.cache((__name__, G, records), lambda: _build(m.nv, G, records))


def _build(dofs, group, records):
    cx = _conv.Context(group)
    fields = (cx.temp(records, 1), cx.temp(records, 1), cx.temp(1, 1, nl.int32), cx.temp(records, 1),
              cx.temp(1, 1, nl.int32), cx.temp(1, 1), cx.temp(1, dofs))
    targets = tuple(tile.slot for tile in emit(cx, *fields))
    shapes, dtypes, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(delta_cost, slope, valid_count, residuals, efc_active, efc_D, efc_J):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (delta_cost, slope, valid_count, residuals, efc_active, efc_D, efc_J)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in targets:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            outputs.append(target)
        return tuple(outputs)

    cx.instructions['DMA'] += len(fields) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        shapes[:len(fields)], dtypes[:len(fields)])
