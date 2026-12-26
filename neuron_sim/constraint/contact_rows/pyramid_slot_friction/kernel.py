"""Assemble addressed pyramidal rows using this frame's compact friction records."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_scatter_friction as scatter
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.contact_rows import pyramid_slot_row_ranges as ranges
from neuron_sim.types import Binding

BINDING = Binding('pyramid_slot_friction', ('contact_dim', 'efc_address', 'axis_jac', 'friction', 'record_to_slot',
                                           'contact_friction', 'efc_J'), ('efc_J',))


def emit(cx, contact_dim, efc_address, axis_jac, friction, record_to_slot, contact_friction, efc_J):
    """Borrow resident inputs; return an owned row tile."""
    slots = contact_dim.shape[0]
    if contact_friction.shape != (slots, 5):
        raise ValueError('expected a five-component friction vector per fixed slot')
    mapped = scatter.emit(cx, friction, record_to_slot, contact_friction)
    column = cx.temp(slots * 5, 1)
    if slots:
        cx.ops.append(('friction_column', column.slot, mapped.slot, None))
        cx.instructions['Vector'] += 1
    cx.release(mapped)
    result = ranges.emit(cx, contact_dim, efc_address, axis_jac, column, efc_J)
    cx.release(column)
    return result


def execute_ops(tiles, ops):
    for instruction in ops:
        if instruction[0] == 'friction_column':
            dest, source = (tiles[index] for index in instruction[1:3])
            nisa.tensor_copy(dst=dest, src=source.reshape(dest.shape), engine=nisa.vector_engine)
        else:
            scatter.execute_ops(tiles, (instruction,), ranges.execute_ops)


def build(m, G=1):
    """Private probe with model-sized row storage and padded compact records."""
    def make():
        slots = make_contact_layout(m).ncon_max
        rows = make_constraint_layout(m).nefc_max
        sizes = ((slots, 1), (slots, 1), (slots * 6 * m.nv, 1), (slots, 5), (1, slots), (slots, 5), (rows * m.nv, 1))
        types = (np.int32, np.int32, np.float32, np.float32, np.int32, np.float32, np.float32)
        cx = _conv.Context(G)
        inputs = tuple(cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
                       for size, dtype in zip(sizes, types, strict=True))
        dest = emit(cx, *inputs).slot
        shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

        @nki.jit
        def kernel(contact_dim, efc_address, axis_jac, friction, record_to_slot, contact_friction, efc_J):
            tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
            for index, source in enumerate((contact_dim, efc_address, axis_jac, friction, record_to_slot,
                                            contact_friction, efc_J)):
                nisa.dma_copy(dst=tiles[index], src=source)
            execute_ops(tiles, ops)
            output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[dest])
            return (output,)

        cx.instructions['DMA'] += len(inputs) + 1
        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)], types)

    return m.cache((__name__, G), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
