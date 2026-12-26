# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed equality-only Newton direction. batched Jv with padded rows. compose resident solve and projection.
"""Project the current equality-curvature Newton direction onto the search rows."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
from neuron_sim.solver.newton_directions import newton_equality_direction as _newton_equality_direction
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_direction_to_rows",
    summary="Projects the equality-curvature Newton direction onto the constraint search rows.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_direction_to_rows', ('M', 'grad', 'efc_J', 'efc_active', 'eq_J', 'eq_D', 'eq_active'),
                  ('Jv',))


def emit(cx, model, matrix, grad, efc_J, efc_active, *equality):
    """Consume the exclusive gradient slot; borrow other inputs and return an owned row column."""
    direction = _newton_equality_direction.emit(cx, model, matrix, grad, *equality)
    rate = _linesearch_row_rate.emit(cx, efc_J, efc_active, direction)
    cx.release(direction)
    return rate


def execute_ops(slots, ops):
    def solve_ops(slots, ops):
        _newton_equality_curvature.execute_ops(slots, ops, _chol.execute_ops)

    _matvec.execute_ops(slots, ops, solve_ops)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_constraint_layout(model)
    rows, dofs, ne = layout.nefc_max, model.nv, layout.ne
    if not rows or not dofs:
        raise ValueError('standalone measurement requires nonempty search rows and DOFs')
    inputs = (cx.temp(model.nC, 1), cx.temp(dofs, 1), cx.temp(rows, dofs), cx.temp(rows, 1, nl.int32))
    if ne:
        inputs += (cx.temp(ne, dofs), cx.temp(ne, 1), cx.temp(ne, 1, nl.int32))
    result = emit(cx, model, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    def lower(args):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    if ne:
        @nki.jit
        def kernel(matrix, grad, jac, active, eq_jac, diagonal, eq_active):
            return lower((matrix, grad, jac, active, eq_jac, diagonal, eq_active))
    else:
        @nki.jit
        def kernel(matrix, grad, jac, active):
            return lower((matrix, grad, jac, active))

    names = BINDING.reads[:len(inputs)]
    ports = (shapes[0][:3], shapes[1][:3], *shapes[2:len(names)])
    dtypes = (np.float32, np.float32, np.float32, np.int32, np.float32, np.float32, np.int32)[:len(names)]
    cx.instructions['DMA'] += len(names) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, ports, dtypes, input_names=names)
