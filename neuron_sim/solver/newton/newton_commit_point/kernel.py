"""Commit both resident Newton fields from the record named by the source index."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton.newton_stop_commit import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('_newton_commit_point', ('source_index', 'qacc_records', 'efc_force_records'), ('qacc', 'efc_force'))


def emit(cx, source_index, records):
    """Borrow an int32 index and chronological (qacc, efc_force) column pairs.

    Record zero is the start; the caller supplies an in-range index per lane.
    Return two new columns; lower with execute_ops.
    """
    if not records or len(records[0]) != 2 or source_index.shape != (1, 1) or cx.dtypes[source_index.slot] != nl.int32:
        raise ValueError('expected an int32 source index and nonempty paired records')
    outputs = tuple(cx.temp(*field.shape) for field in records[0])
    for index, pair in enumerate(records):
        mask = cx.binary('ge', source_index, index) if index else None
        for dest, field in zip(outputs, pair, strict=True):
            if field.shape != dest.shape or field.shape[1] != 1 or cx.dtypes[field.slot] != nl.float32:
                raise ValueError('record fields must be matching float32 columns')
            if field.shape[0]:
                if index == 0:
                    cx.issue('copy', dest, field)
                else:
                    cx.ops.append(('newton_commit', dest.ref(), field.ref(), mask.ref()))
                    cx.instructions['Vector'] += 1
        if mask is not None:
            cx.release(mask)
    return outputs


def build(m, G=1):
    cx = _conv.Context(G)
    count = max(2, m.opt.ls_iterations)
    widths = (m.nv, make_constraint_layout(m).nefc_max)
    source = cx.temp(1, 1, nl.int32)
    banks = tuple(cx.temp(count * width, 1) for width in widths)
    records = [tuple(bank.rows(index * width, width) for bank, width in zip(banks, widths, strict=True))
               for index in range(count)]
    result = emit(cx, source, records)
    inputs = [field.slot for field in (source, *banks) if field.shape[0]]
    outputs = [field.slot for field in result if field.shape[0]] or [source.slot]
    reads = tuple(name for name, field in zip(BINDING.reads, (source, *banks), strict=True) if field.shape[0])
    writes = tuple(name for name, field in zip(BINDING.writes, result, strict=True) if field.shape[0]) or ('_empty',)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(source_index, first_bank=None, second_bank=None):
        args = (source_index, first_bank, second_bank)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in inputs), ('int32',) + ('float32',) * (len(inputs) - 1),
                        reads, writes)
