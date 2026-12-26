# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: single limit row in resident tiles.
"""Resident curvature of the equality prefix and one selected unilateral row."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_equality_curvature import kernel as equality
from neuron_sim.solver.newton import newton_limit_curvature as limit
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_equality_limit_block",
    summary="Newton curvature of the equality rows and one selected unilateral row, without the mass matrix.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_equality_limit_block', ('efc_J', 'efc_D', 'active'), ('curvature',))


def emit(cx, efc_J, efc_D, active, ne, limit_row):
    """Borrow J, D and trial quadratic states. Caller owns the returned block (excluding M)."""
    rows, _ = efc_J.shape
    if efc_D.shape != (rows, 1) or active.shape != (rows, 1) or not 0 <= ne <= limit_row < rows:
        raise ValueError('expected an equality prefix and a separate limit row with D and trial state')
    block = limit.emit(cx, active.rows(limit_row, 1), efc_D.rows(limit_row, 1), efc_J.rows(limit_row, 1))
    return equality.emit_equality_curvature(cx, block, efc_J.rows(0, ne), efc_D.rows(0, ne), active.rows(0, ne))


def execute_ops(slots, ops, lower=_conv.execute_ops):
    def lower_limit(storage, stream):
        limit.execute_ops(storage, stream, lower)

    equality.execute_ops(slots, ops, lower_limit)


def build(m, G=1):
    """Kernel of equality rows followed immediately by the selected limit row."""
    return m.cache((__name__, G), lambda: _build(m.nv, make_constraint_layout(m).ne, G))


def _build(dofs, ne, group):
    cx = _conv.Context(group)
    jac = cx.temp(ne + 1, dofs)
    diagonal = cx.temp(ne + 1, 1)
    active = cx.temp(ne + 1, 1, nl.int32)
    result = emit(cx, jac, diagonal, active, ne, ne).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(jacobian, weights, states):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((jacobian, weights, states)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] = 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:3], (np.float32, np.float32, np.int32))
