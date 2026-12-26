"""Read the accepted budget witness from resident evaluation records."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_stop_commit import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="accepted_trace_record",
    summary="Accepted line-search step, constraint force and cost change selected from resident evaluation records.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_accepted_trace_record', ('source_index', 'alpha_records', 'cost_records', 'efc_force_records'),
                  ('alpha', 'efc_force', 'delta_cost'))


def emit(cx, source_index, records):
    """Borrow the in-prefix index and chronological (alpha, efc_force, absolute cost) tiles.

    Record zero is the start. Return three owned tiles in BINDING.writes order;
    lower with execute_ops for the row-broadcast predicate.
    """
    if not records or source_index.shape != (1, 1) or cx.dtypes[source_index.slot] != nl.int32:
        raise ValueError('expected a nonempty record bank and an int32 scalar index')
    _, start_force, start_cost = records[0]
    shapes = ((1, 1), (start_force.shape[0], 1), (1, 1))
    alpha, force, cost = outputs = tuple(cx.temp(*shape) for shape in shapes)
    for index, record in enumerate(records):
        mask = cx.binary('ge', source_index, index) if index else None
        for dest, src in zip(outputs, record, strict=True):
            if src.shape != dest.shape or cx.dtypes[src.slot] != nl.float32:
                raise ValueError('expected float32 scalar alpha, row-force column and scalar cost')
            if src.shape[0]:
                if mask is None:
                    cx.issue('copy', dest, src)
                else:
                    cx.ops.append(('newton_commit', dest.ref(), src.ref(), mask.ref()))
                    cx.instructions['Vector'] += 1
        if mask is not None:
            cx.release(mask)
    delta = cx.binary('sub', cost, start_cost)
    cx.release(cost)
    return alpha, force, delta


def build(m, G=1):
    cx = _conv.Context(G)
    count, rows = max(2, m.opt.ls_iterations), make_constraint_layout(m).nefc_max
    source = cx.temp(1, 1, nl.int32)
    alpha, cost, force = cx.temp(count, 1), cx.temp(count, 1), cx.temp(count * rows, 1)
    records = [(alpha.rows(index, 1), force.rows(index * rows, rows), cost.rows(index, 1)) for index in range(count)]
    outputs = emit(cx, source, records)
    inputs = (source, alpha, cost, force) if rows else (source, alpha, cost)
    dests = tuple(tile.slot for tile in outputs if tile.shape[0])
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(dests)

    @nki.jit
    def kernel(source_index, alpha_records, cost_records, efc_force_records=None):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        args = (source_index, alpha_records, cost_records, efc_force_records)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for slot in dests:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    writes = tuple(name for name, tile in zip(BINDING.writes, outputs, strict=True) if tile.shape[0])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[tile.slot] for tile in inputs), ('int32',) + ('float32',) * (len(inputs) - 1),
                        BINDING.reads[:len(inputs)], writes)
