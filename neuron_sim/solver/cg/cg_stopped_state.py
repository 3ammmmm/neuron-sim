"""Carry a CG endpoint pair across the round boundary, independently per environment."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.cg.cg_start_select import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_stopped_state",
    summary="Carry a CG endpoint pair across the round boundary, independently per environment.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_stopped_state', ('active', 'qacc', 'efc_force', 'candidate_qacc', 'candidate_force'),
                  ('qacc', 'efc_force'))


def emit(cx, active, qacc, efc_force, candidate_qacc, candidate_force):
    """Borrow the entry bit and the current/selected pairs; return two new owned tiles.

    Candidates are endpoints after step selection (including zero steps). Use the
    previous round's next_active here, not the stop decision for this endpoint.
    Lower the enclosing stream with execute_ops.
    """
    if active.shape != (1, 1):
        raise ValueError('expected one entry bit per environment')
    outputs = []
    for current, candidate in ((qacc, candidate_qacc), (efc_force, candidate_force)):
        if candidate.shape != current.shape or current.shape[1] != 1:
            raise ValueError('expected matching current and selected columns')
        result = cx.temp(*current.shape)
        if current.shape[0]:
            cx.issue('copy', result, current)
            cx.ops.append(('cg_copy_if', result.ref(), candidate.ref(), active.ref()))
            cx.instructions['Vector'] += 1
        outputs.append(result)
    return tuple(outputs)


def build(m, G=1):
    cx = _conv.Context(G)
    rows = make_constraint_layout(m).nefc_max
    inputs = [cx.temp(1, 1, nl.int32), *(cx.temp(size, 1) for size in (m.nv, rows, m.nv, rows))]
    outputs = emit(cx, *inputs)
    sources = tuple(tile.slot for tile in inputs if tile.shape[0])
    targets = tuple(tile.slot for tile in outputs if tile.shape[0])
    names = tuple(name for name, tile in zip(BINDING.writes, outputs, strict=True) if tile.shape[0])
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = targets or (inputs[0].slot,)
    cx.instructions['DMA'] += len(sources) + len(targets)

    @nki.jit
    def kernel(port0, port1=None, port2=None, port3=None, port4=None):
        args = (port0, port1, port2, port3, port4)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for pos, slot in enumerate(sources):
            nisa.dma_copy(dst=slots[slot], src=args[pos])
        execute_ops(slots, ops)
        results = []
        for slot in targets:
            value = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            results.append(value)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[index] for index in sources), tuple(types[index] for index in sources),
                        tuple(BINDING.reads[index] for index in sources), names or ('_empty',))
