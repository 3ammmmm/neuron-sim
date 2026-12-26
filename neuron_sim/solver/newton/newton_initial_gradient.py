# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident matvecs.
"""Evaluate both Newton starts and differentiate the selected objective point."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.newton import newton_start as _newton_start, newton_trial_gradient as _newton_trial_gradient
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_initial_gradient",
    summary="Evaluate both Newton starts and the gradient at the selected starting point.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_initial_gradient',
                  ('qacc_warmstart', 'qacc_smooth', 'M', 'qfrc_smooth', 'efc_J', 'efc_aref',
                   'efc_D', 'efc_active', 'efc_frictionloss', 'contact_friction'),
                  ('qacc', *_newton_trial_gradient.BINDING.writes))


def _evaluate(cx, model, fields, candidate):
    state = _solver.emit_init_context(cx, model, dict(fields, qacc=candidate))
    cost, force = state.pop('cost'), state.pop('efc_force')
    for tile in state.values():
        cx.release(tile)
    return cost, force


def emit(cx, model, fields):
    """Borrow solver inputs; return owned qacc, Ma, constraint and gradient columns."""
    warm, smooth = fields['qacc_warmstart'], fields['qacc_smooth']
    warm_cost, warm_force = _evaluate(cx, model, fields, warm)
    smooth_cost, smooth_force = _evaluate(cx, model, fields, smooth)
    start = _newton_start.emit(cx, warm, smooth, warm_cost, smooth_cost)
    force = _newton_start.emit(cx, warm_force, smooth_force, warm_cost, smooth_cost)
    for tile in (warm_force, smooth_force, warm_cost, smooth_cost):
        cx.release(tile)
    gradient = _newton_trial_gradient.emit(cx, model, fields['M'], start, fields['qfrc_smooth'], fields['efc_J'], force)
    cx.release(force)
    return start, *gradient


def execute_ops(slots, ops):
    _newton_start.execute_ops(slots, ops, _solver.execute_ops)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows, dofs = make_constraint_layout(model).nefc_max, model.nv
    column = (dofs, 1)
    sizes = (column, column, (len(model.M_colind), 1), column, (rows, dofs), *((rows, 1),) * 4,
             (len(make_contact_layout(model).contact_dim), 5))
    cx = _conv.Context(group)
    fields = {name: cx.temp(*size, nl.int32 if name == 'efc_active' else nl.float32)
              for name, size in zip(BINDING.reads, sizes, strict=True)}
    targets = tuple(tile.slot for tile in emit(cx, model, fields))
    sources = tuple(name for name, tile in fields.items() if all(tile.shape))
    indices = tuple(fields[name].slot for name in sources)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(indices) + len(targets)

    @nki.jit
    def kernel(warm, smooth, mass, qfrc, input4=None, input5=None, input6=None, input7=None, input8=None, input9=None):
        args = (warm, smooth, mass, qfrc, input4, input5, input6, input7, input8, input9)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(indices):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        result = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple(shapes[index] for index in indices), tuple(types[index] for index in indices), sources)
