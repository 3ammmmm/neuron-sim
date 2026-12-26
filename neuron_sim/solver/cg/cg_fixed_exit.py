"""Finish the last CG round from its entry state and an evaluated trial endpoint."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.cg import cg_stopped_state as _cg_stopped_state
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.core import solver_final_constraint_force as _solver_final_constraint_force
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_fixed_exit",
    summary="Commit the last CG round from its entry state and an evaluated trial endpoint.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_cg_fixed_exit', ('active', 'alpha', 'qacc', 'efc_force', 'candidate_qacc', 'candidate_force',
                                    'efc_active', 'efc_J'), ('qacc', 'qfrc_constraint'))


def emit(cx, active, alpha, qacc, efc_force, candidate_qacc, candidate_force, efc_active, efc_J):
    """Borrow pre-commit tiles; return owned acceleration and generalized force tiles."""
    if active.shape != (1, 1) or alpha.shape != active.shape or qacc.shape != (efc_J.shape[1], 1):
        raise ValueError('expected scalar participation and step, and one acceleration per Jacobian column')
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    positive = cx.binary('greater', alpha, zero)
    cx.release(zero)
    accept = cx.binary('mul', positive, active)
    cx.release(positive)
    acceleration, force = _cg_stopped_state.emit(cx, accept, qacc, efc_force, candidate_qacc, candidate_force)
    cx.release(accept)
    generalized = _solver_final_constraint_force.emit(cx, force, efc_active, efc_J)
    cx.release(force)
    return acceleration, generalized


def execute_ops(slots, ops, lower=_conv.execute_ops):
    def lower_commit(storage, stream):
        _cg_stopped_state.execute_ops(storage, stream, lower)

    _matvec.execute_ops(slots, ops, lower_commit)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    dofs = model.nv
    rows = make_constraint_layout(model).nefc_max if dofs else 0
    inputs = [cx.temp(1, 1, nl.int32), cx.temp(1, 1), *(cx.temp(size, 1) for size in (dofs, rows, dofs, rows)),
              cx.temp(rows, 1, nl.int32), cx.temp(rows, dofs)]
    targets = tuple(tile.slot for tile in emit(cx, *inputs)) if dofs else ()
    if not targets:
        empty = cx.temp(1, 1)
        cx.issue('fill', empty, empty, 0.)
        targets = (empty.slot,)
    sources = tuple(tile.slot for tile in inputs if dofs and all(tile.shape))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    peak = cx.peak
    cx.instructions['DMA'] += len(sources) + len(targets)

    @nki.jit
    def kernel(port0=None, port1=None, port2=None, port3=None, port4=None, port5=None, port6=None, port7=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (port0, port1, port2, port3, port4, port5, port6, port7)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for pos, slot in enumerate(sources):
            nisa.dma_copy(dst=slots[slot], src=args[pos])
        execute_ops(slots, ops)
        results = []
        for slot in targets:
            value = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            results.append(value)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        tuple(shapes[slot] for slot in sources), tuple(types[slot] for slot in sources),
                        tuple(BINDING.reads[slot] for slot in sources), BINDING.writes if dofs else ('_empty',))
