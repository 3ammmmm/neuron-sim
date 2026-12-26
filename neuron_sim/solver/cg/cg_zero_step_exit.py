"""Carry the zero-step selection mask separately from scheduled and accepted CG counts."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.cg import cg_stopped_state as _cg_stopped_state
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_zero_step_exit",
    summary="Commit one CG round and carry the zero-step selection mask beside the round counts.",
    reference=(),
    kernel=("build", "FIELDS", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

FIELDS = ('qacc', 'efc_force', 'qfrc_constraint')
BINDING = Binding('_cg_zero_step_exit',
                  ('active', 'adopted_nonzero', 'tolerance_stop', 'rounds', 'solver_niter',
                   *FIELDS, *('candidate_' + name for name in FIELDS)),
                  ('committed', 'next_active', 'rounds', 'solver_niter', *FIELDS))


def execute_ops(slots, ops):
    _contact_compact.execute_ops(slots, ops, lower=_cg_stopped_state.execute_ops)


def _increment(cx, count, bit):
    result = cx.temp(1, 1, nl.int32)
    cx.ops.append(('compact_add_int32', result.ref(), count.ref(), bit.ref()))
    cx.instructions['GpSimd'] += 1
    return result


def emit(cx, active, adopted_nonzero, tolerance_stop, rounds, solver_niter, current, candidate, *, mode, iterations):
    """One invocation; borrow inputs, return owned outputs in BINDING order.

    rounds counts calls already made, not selected endpoints. adopted_nonzero
    is the search's decision, not a candidate displacement. tolerance_stop is
    the caller's positive-tolerance certificate for the selected endpoint.
    Both modes may issue calls with no active lanes.
    """
    if mode not in ('training', 'validation') or iterations < 0:
        raise ValueError('expected an explicit CG mode and nonnegative budget')
    if any(tile.shape != (1, 1) for tile in (active, adopted_nonzero, tolerance_stop, rounds, solver_niter)):
        raise ValueError('expected per-environment scalar control ports')
    scheduled = cx.temp(1, 1, nl.int32)
    cx.issue('lt', scheduled, rounds, int(iterations))
    completed = _increment(cx, rounds, scheduled)
    commit = cx.temp(1, 1, nl.int32)
    cx.issue('mul', commit, scheduled, active)
    cx.issue('mul', commit, commit, adopted_nonzero)
    cx.release(scheduled)
    accepted = _increment(cx, solver_niter, commit)
    next_active = cx.temp(1, 1, nl.int32)
    cx.issue('lt', next_active, completed, int(iterations))
    cx.issue('mul', next_active, next_active, commit)
    if mode == 'validation':
        keep = cx.temp(1, 1, nl.int32)
        cx.issue('lt', keep, tolerance_stop, 1)
        cx.issue('mul', next_active, next_active, keep)
        cx.release(keep)
    qacc, force, generalized = current
    trial, trial_force, trial_generalized = candidate
    pair = _cg_stopped_state.emit(cx, commit, qacc, force, trial, trial_force)
    result = cx.temp(*generalized.shape)
    if generalized.shape != trial_generalized.shape or generalized.shape != qacc.shape:
        raise ValueError('generalized force must have the acceleration layout')
    if generalized.shape[0]:
        cx.issue('copy', result, generalized)
        cx.ops.append(('cg_copy_if', result.ref(), trial_generalized.ref(), commit.ref()))
        cx.instructions['Vector'] += 1
    return commit, next_active, completed, accepted, *pair, result


def build(m, G=1, *, mode):
    cx = _conv.Context(G)
    controls = tuple(cx.temp(1, 1, nl.int32) for _ in range(5))
    sizes = (m.nv, make_constraint_layout(m).nefc_max, m.nv)
    states = tuple(tuple(cx.temp(size, 1) for size in sizes) for _ in range(2))
    outputs = emit(cx, *controls, *states, mode=mode, iterations=m.opt.iterations)
    inputs = (*controls, *states[0], *states[1])
    sources = tuple(tile.slot for tile in inputs if tile.shape[0])
    targets = tuple(tile.slot for tile in outputs if tile.shape[0])
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sources) + len(targets)

    @nki.jit
    def kernel(bit, step, stop, rounds, niter, port0=None, port1=None, port2=None, port3=None, port4=None, port5=None):
        ports = (bit, step, stop, rounds, niter, port0, port1, port2, port3, port4, port5)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(sources):
            nisa.dma_copy(dst=slots[slot], src=ports[index])
        execute_ops(slots, ops)
        results = []
        for slot in targets:
            value = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            results.append(value)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in sources), tuple(types[slot] for slot in sources),
                        tuple(BINDING.reads[slot] for slot in sources),
                        tuple(name for name, tile in zip(BINDING.writes, outputs, strict=True) if tile.shape[0]))
