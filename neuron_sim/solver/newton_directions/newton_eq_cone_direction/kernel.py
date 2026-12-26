"""One resident Newton direction and its row projection for a mixed constraint block."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
from neuron_sim.solver.newton import newton_cone_curvature as _newton_cone_curvature
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.solver.newton_directions import newton_direction_to_rows as _newton_direction_to_rows
from neuron_sim.solver.newton.newton_eq_cone_block import kernel as _newton_eq_cone_block
from neuron_sim.types import Binding

BINDING = Binding('_newton_eq_cone_direction', (*_newton_eq_cone_block.BINDING.reads, 'grad'), ('direction', 'Jv'))


def emit(cx, model, matrix, efc_J, efc_D, active, efc_active, Jaref, fri, grad, cone=0):
    """Borrow the constraint fields; overwrite grad and return it with an owned row column."""
    block = _newton_eq_cone_block.emit(cx, model, matrix, efc_J, efc_D, active, efc_active, Jaref, fri, cone)
    direction = _newton_direction.emit(cx, block, grad)
    cx.release(block)
    return direction, _linesearch_row_rate.emit(cx, efc_J, efc_active, direction)


def execute_ops(slots, ops):
    _newton_cone_curvature.execute_ops(slots, ops, lower=_newton_direction_to_rows.execute_ops)


def build(m, G=1, *, cone=0):
    return m.cache((__name__, G, cone), lambda: _build(m, G, cone))


def _build(model, group, cone):
    cx = _conv.Context(group)
    rows = make_constraint_layout(model).nefc_max
    _, dim = _newton_eq_cone_block._cone_slice(model, cone)
    inputs = (cx.temp(model.nC, 1), cx.temp(rows, model.nv), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32),
              cx.temp(rows, 1, nl.int32), cx.temp(rows, 1), cx.temp(dim, 1), cx.temp(model.nv, 1))
    direction, rates = (tile.slot for tile in emit(cx, model, *inputs, cone=cone))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    direction_shape = shapes[direction][:3]

    @nki.jit
    def kernel(matrix, efc_J, efc_D, active, efc_active, Jaref, fri, grad):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, efc_J, efc_D, active, efc_active, Jaref, fri, grad)):
            nisa.dma_copy(dst=slots[index], src=source.reshape(shapes[index]))
        execute_ops(slots, ops)
        output = nl.ndarray(direction_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        row_output = nl.ndarray(shapes[rates], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[direction].reshape(direction_shape))
        nisa.dma_copy(dst=row_output, src=slots[rates])
        return output, row_output

    cx.instructions['DMA'] += len(inputs) + 2
    ports = (shapes[0][:3], *shapes[1:len(inputs) - 1], direction_shape)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, ports, dtypes[:len(inputs)])
