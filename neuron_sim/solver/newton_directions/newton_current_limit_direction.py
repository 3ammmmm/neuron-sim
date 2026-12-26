"""Newton direction from raw inertia and one current unilateral limit row."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton import newton_limit_curvature as _newton_limit_curvature
from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_current_limit_direction",
    summary="Newton direction from the raw mass matrix plus the curvature of one current unilateral limit row.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_current_limit_direction', ('M', 'active', 'efc_D', 'efc_J', 'grad'), ('direction',))


def emit(cx, model, matrix, active, efc_D, efc_J, grad):
    """Borrow raw M and current row; overwrite the exclusive gradient with the direction."""
    mass = _newton_mass_base.emit_mass_base(cx, model, matrix)
    limit = _newton_limit_curvature.emit(cx, active, efc_D, efc_J)
    cx.issue('add', mass, mass, limit)
    cx.release(limit)
    direction = _newton_direction.emit(cx, mass, grad)
    cx.release(mass)
    return direction


def execute_ops(slots, ops):
    _newton_limit_curvature.execute_ops(slots, ops, _chol.execute_ops)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    matrix, active, diagonal = cx.temp(model.nC, 1), cx.temp(1, 1, nl.int32), cx.temp(1, 1)
    row, grad = cx.temp(1, model.nv), cx.temp(model.nv, 1)
    result = emit(cx, model, matrix, active, diagonal, row, grad).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    vector_shape = shapes[grad.slot][:3]

    @nki.jit
    def kernel(matrix, active, diagonal, row, grad):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((matrix, active, diagonal, row, grad)):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        execute_ops(slots, ops)
        output = nl.ndarray(vector_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result].reshape(vector_shape))
        return output

    ports = (shapes[matrix.slot][:3], shapes[active.slot], shapes[diagonal.slot], shapes[row.slot], vector_shape)
    cx.instructions['DMA'] += len(ports) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, ports, (np.float32, np.int32, np.float32, np.float32, np.float32))
