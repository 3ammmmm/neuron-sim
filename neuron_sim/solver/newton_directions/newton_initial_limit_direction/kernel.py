# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched initial limit direction. resident matvecs.
"""First Newton direction for unilateral limits, from two unevaluated starts."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton_directions import newton_current_limit_direction as _newton_current_limit_direction
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton import (
    newton_initial_gradient as _newton_initial_gradient,
    newton_limit_curvature as _newton_limit_curvature,
    newton_trial_gradient as _newton_trial_gradient,
)
from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

BINDING = Binding('_newton_initial_limit_direction', _newton_initial_gradient.BINDING.reads,
                  ('use_warmstart', 'qacc', 'active', 'grad', 'direction'))


def _candidate(cx, model, fields, qacc):
    context = _solver.emit_init_context(cx, model, dict(fields, qacc=qacc))
    keep = tuple(context.pop(key) for key in ('cost', 'efc_force', 'active'))
    for tile in context.values():
        cx.release(tile)
    return keep


def emit(cx, model, fields):
    """Borrow raw solver fields; return five owned tiles in BINDING.writes order."""
    warm, smooth = fields['qacc_warmstart'], fields['qacc_smooth']
    warm_cost, force, active = _candidate(cx, model, fields, warm)
    smooth_cost, smooth_force, smooth_active = _candidate(cx, model, fields, smooth)
    rejected = cx.binary('greater', warm_cost, smooth_cost)
    cx.release(warm_cost)
    cx.release(smooth_cost)
    use_warm = cx.temp(1, 1, nl.int32)
    cx.issue('le', use_warm, rejected, 0.)
    start = cx.temp(*warm.shape)
    cx.issue('copy', start, warm)
    for dest, alternate in ((start, smooth), (active, smooth_active), (force, smooth_force)):
        if dest.shape[0]:
            cx.ops.append(('cg_copy_if', dest.ref(), alternate.ref(), rejected.ref()))
            cx.instructions['Vector'] += 1
    for tile in (smooth_force, smooth_active, rejected):
        cx.release(tile)
    matrix, jac = fields['M'], fields['efc_J']
    ma, constraint, grad = _newton_trial_gradient.emit(cx, model, matrix, start, fields['qfrc_smooth'], jac, force)
    for tile in (ma, constraint, force):
        cx.release(tile)
    hessian = _newton_mass_base.emit_mass_base(cx, model, matrix)
    for row in range(active.shape[0]):
        block = _newton_limit_curvature.emit(cx, active.rows(row, 1), fields['efc_D'].rows(row, 1), jac.rows(row, 1))
        cx.issue('add', hessian, hessian, block)
        cx.release(block)
    work = cx.temp(*grad.shape)
    cx.issue('copy', work, grad)
    direction = _newton_direction.emit(cx, hessian, work)
    cx.release(hessian)
    return use_warm, start, active, grad, direction


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] in ('limit_outer', 'broadcast_mul', 'block_sub', 'rhs_sum', 'nonpositive'):
            _newton_current_limit_direction.execute_ops(slots, (instruction,))
        else:
            _newton_initial_gradient.execute_ops(slots, (instruction,))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows, dofs = make_constraint_layout(model).nefc_max, model.nv
    column = (dofs, 1)
    sizes = (column, column, (model.nC, 1), column, (rows, dofs), *((rows, 1),) * 4,
             (len(make_contact_layout(model).contact_dim), 5))
    cx = _conv.Context(group)
    fields = {name: cx.temp(*size, nl.int32 if name == 'efc_active' else nl.float32)
              for name, size in zip(BINDING.reads, sizes, strict=True)}
    outputs = dict(zip(BINDING.writes, emit(cx, model, fields), strict=True))
    sources = tuple(name for name, tile in fields.items() if all(tile.shape))
    names = tuple(name for name, tile in outputs.items() if all(tile.shape))
    indices = tuple(fields[name].slot for name in sources)
    targets = tuple(outputs[name].slot for name in names)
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
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple(shapes[index] for index in indices), tuple(types[index] for index in indices),
                        sources, names)
