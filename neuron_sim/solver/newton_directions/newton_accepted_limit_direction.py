"""Replay one accepted Newton record for a single limit row, without searching."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.newton import (
    newton_accepted_limit as _newton_accepted_limit,
    newton_trial_gradient as _newton_trial_gradient,
)
from neuron_sim.solver.newton.newton_commit_point import kernel as _newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_accepted_limit_direction",
    summary="Newton direction recomputed from one accepted point record for a single limit row.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_accepted_limit_direction',
                  ('source_index', 'qacc_records', 'efc_force_records', 'residuals', 'M',
                   'qfrc_smooth', 'efc_active', 'efc_D', 'efc_J'),
                  ('qacc', 'efc_force', 'accepted_residual', 'active', 'grad', 'curvature', 'direction'))


def emit(cx, model, index, records, residuals, matrix, smooth, present, diagonal, jac):
    """Borrow aligned chronological columns; all returned tiles are independently owned."""
    if len(records) != residuals.shape[0]:
        raise ValueError('point and limit records must be aligned')
    qacc, force = _newton_commit_point.emit(cx, index, records)
    ma, constraint, grad = _newton_trial_gradient.emit(cx, model, matrix, qacc, smooth, jac, force)
    cx.release(ma)
    cx.release(constraint)
    residual, active, limit = _newton_accepted_limit.emit_indexed(cx, index, residuals, present, diagonal, jac)
    hessian = _newton_mass_base.emit_mass_base(cx, model, matrix)
    cx.issue('add', hessian, hessian, limit)
    cx.release(limit)
    factor, rhs = cx.temp(*hessian.shape), cx.temp(*grad.shape)
    cx.issue('copy', factor, hessian)
    cx.issue('copy', rhs, grad)
    direction = _newton_direction.emit(cx, factor, rhs)
    cx.release(factor)
    return qacc, force, residual, active, grad, hessian, direction


def execute_ops(slots, ops):
    for op in ops:
        if op[0] == 'newton_commit':
            _newton_commit_point.execute_ops(slots, (op,))
        elif op[0] == 'limit_outer':
            _newton_accepted_limit.execute_ops(slots, (op,))
        else:
            _matvec.execute_ops(slots, (op,), _chol.execute_ops)


def build(m, G=1, *, record_count=None):
    count = max(2, m.opt.ls_iterations) if record_count is None else record_count
    if count < 1:
        raise ValueError('record zero must exist')
    return m.cache((__name__, G, count), lambda: _build(m, G, count))


def _build(model, group, count):
    cx = _conv.Context(group)
    dofs = model.nv
    index, accs, forces = cx.temp(1, 1, nl.int32), cx.temp(count * dofs, 1), cx.temp(count, 1)
    residuals, matrix, smooth = cx.temp(count, 1), cx.temp(model.nC, 1), cx.temp(dofs, 1)
    present, diagonal, jac = cx.temp(1, 1, nl.int32), cx.temp(1, 1), cx.temp(1, dofs)
    records = [(accs.rows(offset * dofs, dofs), forces.rows(offset, 1)) for offset in range(count)]
    outputs = tuple(tile.slot for tile in emit(cx, model, index, records, residuals, matrix, smooth,
                                               present, diagonal, jac))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(BINDING.reads)
    cx.instructions['DMA'] += ports + len(outputs)

    @nki.jit
    def kernel(index, accs, forces, residuals, matrix, smooth, present, diagonal, jac):
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((index, accs, forces, residuals, matrix, smooth, present, diagonal, jac)):
            nisa.dma_copy(dst=slots[num], src=field)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:ports], types[:ports])
