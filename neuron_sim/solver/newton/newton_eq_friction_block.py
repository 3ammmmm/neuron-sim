# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident equality/loss block only.
"""Compose Newton curvature in the caller's Context, without solving for a direction."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_friction_curvature import kernel as _newton_friction_curvature
from neuron_sim.solver.newton.newton_equality_curvature.kernel import emit_equality_curvature, execute_ops
from neuron_sim.solver.newton.newton_mass_base.kernel import emit_mass_base
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_eq_friction_block",
    summary="Newton matrix block of the mass term, equality rows and friction-loss rows.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_eq_friction_block', ('M', 'efc_J', 'efc_D', 'active'), ('curvature',))


def emit(cx, model, matrix, efc_J=None, efc_D=None, active=None):
    """Borrow raw M and the equality/loss prefix (active is solver trial state); return an owned dense tile."""
    layout = make_constraint_layout(model)
    block = emit_mass_base(cx, model, matrix)
    if layout.ne:
        emit_equality_curvature(cx, block, efc_J.rows(0, layout.ne), efc_D.rows(0, layout.ne),
                                active.rows(0, layout.ne))
    for row in range(layout.ne, layout.ne + layout.nf):
        term = _newton_friction_curvature.emit(cx, efc_J.rows(row, 1), efc_D.rows(row, 1), active.rows(row, 1))
        cx.issue('add', block, block, term)
        cx.release(term)
    return block


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_constraint_layout(model)
    rows = layout.ne + layout.nf
    inputs = [cx.temp(model.nC, 1)]
    if rows:
        inputs.extend((cx.temp(rows, model.nv), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)))
    result = emit(cx, model, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    def lower(args):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source.reshape(shapes[index]))
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    if rows:
        @nki.jit
        def kernel(matrix, jacobian, weights, active):
            return lower((matrix, jacobian, weights, active))
    else:
        @nki.jit
        def kernel(matrix):
            return lower((matrix,))

    names = BINDING.reads[:len(inputs)]
    cx.instructions['DMA'] = len(names) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, (shapes[0][:3], *shapes[1:len(inputs)]),
                        (np.float32, np.float32, np.float32, np.int32)[:len(inputs)], input_names=names)
