"""One resident equality-only Newton update, starting from raw lower-CSR M."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_equality_direction",
    summary="Newton direction with equality-row curvature, starting from the raw lower-CSR mass matrix.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_equality_direction', ('M', 'grad', 'efc_J', 'efc_D', 'efc_active'), ('direction',))


def emit(cx, model, matrix, grad, *equality):
    """Borrow raw M and equality-only tiles; overwrite the exclusive gradient tile."""
    mass = _newton_mass_base.emit_mass_base(cx, model, matrix)
    if equality:
        _newton_equality_curvature.emit_equality_curvature(cx, mass, *equality)
    direction = _newton_direction.emit(cx, mass, grad)
    cx.release(mass)
    return direction


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    rows = make_constraint_layout(model).ne
    matrix = cx.temp(model.nC, 1)
    grad = cx.temp(model.nv, 1)
    equality = (cx.temp(rows, model.nv), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)) if rows else ()
    direction = emit(cx, model, matrix, grad, *equality).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    vector_shape = shapes[grad.slot][:3]

    def lower(args):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        _newton_equality_curvature.execute_ops(slots, ops, _chol.execute_ops)
        output = nl.ndarray(vector_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[direction].reshape(vector_shape))
        return output

    if rows:
        @nki.jit
        def kernel(matrix, grad, jac, diagonal, active):
            return lower((matrix, grad, jac, diagonal, active))
    else:
        @nki.jit
        def kernel(matrix, grad):
            return lower((matrix, grad))

    names = BINDING.reads if rows else BINDING.reads[:2]
    ports = (shapes[0][:3], vector_shape, *(shapes[tile.slot] for tile in equality))
    dtypes = (np.float32, np.float32, np.float32, np.float32, np.int32)[:len(names)]
    cx.instructions['DMA'] = len(names) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, ports, dtypes, input_names=names)
