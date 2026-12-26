# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: project one cone directly into caller tiles.
"""Replay a budget exit and project one elliptic contact at the adopted point."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import ls_budget_exit_index as _ls_budget_exit_index
from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual
from neuron_sim.solver.newton import newton_cone_curvature as _newton_cone_curvature
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_accepted_cone_curvature",
    summary="Curvature of one elliptic contact at the step adopted by a line-search budget exit.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_accepted_cone_curvature',
                  ('alpha', 'delta_cost', 'slope', 'valid_count', 'Jaref', 'Jv', 'efc_active', 'efc_D', 'fri', 'efc_J'),
                  ('cone_curvature',))
execute_ops = _newton_cone_curvature.execute_ops


def emit(cx, alpha, delta_cost, slope, valid_count, Jaref, Jv, efc_active, efc_D, fri, efc_J):
    """Borrow chronological records (row zero is the start) and contact rows; return owned JᵀHJ."""
    if alpha.shape != delta_cost.shape:
        raise ValueError('step and cost records must have the same shape')
    index = _ls_budget_exit_index.emit(cx, delta_cost, slope, valid_count)
    step = cx.temp(1, 1)
    cx.issue('fill', step, step, 0.)
    for row in range(1, alpha.shape[0]):
        reached = cx.binary('ge', index, row)
        cx.issue('copy_if', step, alpha.rows(row, 1), reached)
        cx.release(reached)
    cx.release(index)
    residual = _trial_row_residual.emit(cx, Jaref, Jv, step, efc_active)
    cx.release(step)
    matrix = _newton_cone_curvature.emit(cx, efc_active, efc_D, residual, fri, efc_J)
    cx.release(residual)
    return matrix


def build(m, G=1, *, dim=3):
    return m.cache((__name__, G, dim), lambda: _build(m.nv, max(2, m.opt.ls_iterations), G, dim))


def _build(dofs, records, group, dim):
    cx = _conv.Context(group)
    fields = (*(cx.temp(records, 1) for _ in range(3)), cx.temp(1, 1, nl.int32), cx.temp(dim, 1), cx.temp(dim, 1),
              cx.temp(dim, 1, nl.int32), cx.temp(dim, 1), cx.temp(dim, 1), cx.temp(dim, dofs))
    output = emit(cx, *fields).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(alpha, delta_cost, slope, valid_count, Jaref, Jv, efc_active, efc_D, fri, efc_J):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (alpha, delta_cost, slope, valid_count, Jaref, Jv, efc_active, efc_D, fri, efc_J)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    cx.instructions['DMA'] += len(fields) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(fields)], dtypes[:len(fields)])
