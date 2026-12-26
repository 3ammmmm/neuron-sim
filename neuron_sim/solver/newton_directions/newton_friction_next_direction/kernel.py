"""Solve the next Newton direction for one friction-loss row at the committed point."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton import (
    newton_accepted_friction as _newton_accepted_friction,
    newton_committed_gradient as _newton_committed_gradient,
)
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.newton.newton_commit_point import kernel as _newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton.newton_friction_curvature import kernel as _newton_friction_curvature
from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
from neuron_sim.types import Binding

BINDING = Binding('_newton_friction_next_direction',
                  ('source_index', 'qacc_records', 'efc_force_records', 'trial_Jaref', 'M',
                   'qfrc_smooth', 'efc_J', 'efc_D', 'efc_frictionloss'), ('direction',))


def emit(cx, model, source, records, residuals, matrix, smooth, jac, diagonal, loss):
    """Borrow aligned chronological records and raw mass; return one owned direction column."""
    if len(records) != residuals.shape[0]:
        raise ValueError('point and residual records must be aligned')
    ma, constraint, grad = _newton_committed_gradient.emit(cx, model, source, records, matrix, smooth, jac)
    cx.release(ma)
    cx.release(constraint)
    curvature = _newton_accepted_friction.emit(cx, source, residuals, jac, diagonal, loss)
    hessian = _newton_mass_base.emit_mass_base(cx, model, matrix)
    cx.issue('add', hessian, hessian, curvature)
    cx.release(curvature)
    direction = _newton_direction.emit(cx, hessian, grad)
    cx.release(hessian)
    return direction


def execute_ops(slots, ops):
    for op in ops:
        if op[0] == 'newton_commit':
            _newton_commit_point.execute_ops(slots, (op,))
        elif op[0] in ('curvature_scale', 'curvature_outer'):
            _newton_friction_curvature.execute_ops(slots, (op,))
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
    source, accs, forces = cx.temp(1, 1, nl.int32), cx.temp(count * dofs, 1), cx.temp(count, 1)
    residuals, matrix, smooth = cx.temp(count, 1), cx.temp(model.nC, 1), cx.temp(dofs, 1)
    jac, diagonal, loss = cx.temp(1, dofs), cx.temp(1, 1), cx.temp(1, 1)
    records = [(accs.rows(offset * dofs, dofs), forces.rows(offset, 1)) for offset in range(count)]
    result = emit(cx, model, source, records, residuals, matrix, smooth, jac, diagonal, loss).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(BINDING.reads)
    output_shape = shapes[result][:3]
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(source, accs, forces, residuals, matrix, smooth, jac, diagonal, loss):
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((source, accs, forces, residuals, matrix, smooth, jac, diagonal, loss)):
            nisa.dma_copy(dst=slots[num], src=field)
        execute_ops(slots, ops)
        direction = nl.ndarray(output_shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=direction, src=slots[result].reshape(output_shape))
        return direction

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:ports], types[:ports])
