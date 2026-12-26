# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: staggered history, one resident round.
"""Commit one or two fixed-budget CG rounds from the same round-zero interface."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.cg import cg_iteration
from neuron_sim.types import Binding, DisableBit

OPERATOR = Operator(
    name="cg_box_budget_exit",
    summary="Final acceleration and constraint forces after a fixed budget of one or two CG rounds.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_BITS = ('efc_active',)
BINDING = Binding('cg_box_budget_exit', ('efc_J', 'efc_D', 'efc_active', 'efc_aref', 'efc_frictionloss',
                                        'qacc_smooth', 'qacc_warmstart', 'qfrc_smooth', 'M', 'qLD', 'qLDiagInv',
                                        'contact_friction'), ('qacc', 'efc_force', 'qfrc_constraint'))


def _initial(cx, model, fields):
    rows = _solver._sum(cx, fields['efc_active'])
    active = cx.temp(1, 1, nl.int32)
    cx.issue('ge', active, rows, 1)
    cx.release(rows)
    qacc = fields['qacc_smooth']
    if not model.opt.disableflags & DisableBit.WARMSTART:
        costs = []
        for key in ('qacc_warmstart', 'qacc_smooth'):
            state = _solver.emit_init_context(cx, model, dict(fields, qacc=fields[key]))
            costs.append(state.pop('cost'))
            for tile in state.values():
                cx.release(tile)
        # Take the warm start only when warm cost <= smooth cost holds, as the reference does:
        # a NaN on either side picks the smooth start.
        rejected = cx.binary('greater', *costs)
        use_warm = cx.binary('le', rejected, 0.)
        for cost in costs:
            cx.issue('le', rejected, cost, float('inf'))
            cx.issue('mul', use_warm, use_warm, rejected)
        cx.issue('mul', use_warm, use_warm, active)
        qacc = cx.binary('copy', qacc)
        _solver._issue(cx, 'cg_copy_if', qacc, fields['qacc_warmstart'], use_warm.ref())
        for tile in (*costs, rejected, use_warm):
            cx.release(tile)
    state = _solver.emit_init_context(cx, model, dict(fields, qacc=qacc))
    cx.release(state.pop('active'))
    cx.release(state.pop('h'))
    grad = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, state['qfrc_constraint'])
    return dict(state, grad=grad, qacc=qacc, entry_active=active)


def emit(cx, model, fields):
    """Borrow raw pre-solve data; only the final physical state escapes."""
    budget = model.opt.iterations
    if budget not in (1, 2) or model.opt.tolerance != 0:
        raise ValueError('expected a fixed training budget of one or two CG rounds')
    rounds = cx.temp(1, 1, nl.int32)
    cx.issue('fill', rounds, rounds, 0)
    history = cx.temp(model.nv, 1)
    cx.issue('fill', history, history, 0.)
    initial = _initial(cx, model, fields)
    base = dict(fields, fri=initial.pop('fri'))
    inputs = dict(base, **initial, rounds=rounds, solver_niter=rounds, gradold=history, Mgradold=history,
                  searchold=history)
    owned = (rounds, history, *(tile for tile in initial.values() if tile != fields['qacc_smooth']))
    for index in range(budget):
        commit = cg_iteration.emit(cx, model, inputs, mode='training')
        for tile in owned:
            cx.release(tile)
        keep = BINDING.writes if index + 1 == budget else (*cg_iteration.BINDING.reads, 'next_active')
        for key in tuple(commit):
            if key not in keep:
                cx.release(commit.pop(key))
        if index + 1 < budget:
            inputs = base | commit
            inputs['entry_active'] = inputs.pop('next_active')
        owned = tuple(commit.values())
    cx.release(base['fri'])
    return commit


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _blocks(ops):
    """Roll exact repetitions of the line-search IR, including all slot operands."""
    following, last = {}, {}
    for index in reversed(range(len(ops))):
        op = ops[index]
        if op in last:
            following[index] = last[op]
        last[op] = index
    blocks = []
    start = index = 0
    while index < len(ops):
        end = following.get(index, index)
        width = end - index
        if width >= 16 and ops[index:end] == ops[end:end + width]:
            body = ops[index:end]
            while ops[end:end + width] == body:
                end += width
            if start < index:
                blocks.append((1, ops[start:index]))
            blocks.append(((end - index) // width, body))
            start = index = end
        else:
            index += 1
    if start < len(ops):
        blocks.append((1, ops[start:]))
    return tuple(blocks)


def _loop(slots, count, body):
    def iteration(index):
        cg_iteration.execute_ops(slots, body)
    nl.fori_loop(0, count, iteration, unroll=False)


def _build(model, group):
    cx = _conv.Context(group)
    rows, dofs = make_constraint_layout(model).nefc_max, model.nv
    sizes = dict.fromkeys(('efc_D', 'efc_aref', 'efc_active', 'efc_frictionloss'), (rows, 1))
    sizes.update(dict.fromkeys(('qacc_warmstart', 'qacc_smooth', 'qfrc_smooth', 'qLDiagInv'), (dofs, 1)))
    sizes.update(efc_J=(rows, dofs), M=(model.nC, 1), qLD=(model.nC, 1),
                 contact_friction=(len(make_contact_layout(model).contact_dim), 5))
    fields = {key: cx.temp(*sizes[key], nl.int32 if key in _BITS else nl.float32) for key in BINDING.reads}
    outputs = emit(cx, model, fields)
    sources = tuple(key for key in BINDING.reads if all(fields[key].shape))
    targets = tuple(key for key in BINDING.writes if all(outputs[key].shape))
    reads, writes = tuple(fields[key].slot for key in sources), tuple(outputs[key].slot for key in targets)
    shapes, types, blocks = tuple(cx.shapes), tuple(cx.dtypes), _blocks(tuple(cx.ops))
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for pos, slot in enumerate(reads):
            nisa.dma_copy(dst=slots[slot], src=args[pos])
        for count, body in blocks:
            if count == 1:
                cg_iteration.execute_ops(slots, body)
            else:
                _loop(slots, count, body)
        result = []
        for slot in writes:
            value = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            result.append(value)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in reads), tuple(np.int32 if key in _BITS else np.float32
                                                                     for key in sources), sources, targets)
