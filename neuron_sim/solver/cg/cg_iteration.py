# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: staggered history, one resident round.
"""CG round boundary: grad is current; gradold, Mgradold and searchold precede it."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import (
    cg_direction_choice as _cg_direction_choice,
    cg_precondition_gradient as _cg_precondition_gradient,
    cg_signed_direction as _cg_signed_direction,
    cg_stop_trace as _cg_stop_trace,
    cg_zero_step_exit as _cg_zero_step_exit,
)
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import Binding, SolverType

OPERATOR = Operator(
    name="cg_iteration",
    summary="One CG round: direction, line search, constraint update and the committed state with its history.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit", "sbuf_bytes", "physical_bound"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_PHYSICAL = _cg_zero_step_exit.FIELDS
_HISTORY = ('grad', 'gradold', 'Mgradold', 'searchold')
_CACHE = ('Ma', 'Jaref', 'cost', 'gauss', 'u', 'dm')
_BITS = ('efc_active', 'entry_active', 'rounds', 'solver_niter')
_LINE_INPUTS = tuple(key for key in _solver_linesearch.BINDING.reads if key != 'search')
BINDING = Binding('cg_iteration', (*_LINE_INPUTS,
                                   'qacc_smooth', 'qLD', 'qLDiagInv', *_HISTORY, *_PHYSICAL[1:], *_BITS[1:]),
                  ('direction', 'alpha', 'improvement', 'committed', 'next_active', 'rounds', 'solver_niter',
                   *_PHYSICAL, *_HISTORY, *_CACHE))


def execute_ops(slots, ops):
    for ins in ops:
        if ins[0] in ('cg_copy_if', 'compact_add_int32'):
            _cg_zero_step_exit.execute_ops(slots, (ins,))
        elif ins[0] == 'cg_sqrt':
            _cg_stop_trace.execute_ops(slots, (ins,))
        else:
            _solver_linesearch.execute_ops(slots, (ins,))


def emit(cx, model, fields, *, mode):
    """Borrow resident inputs; return owned tiles for a single scheduled call.

    Feed next_active back to entry_active, and carry the returned history and
    objective cache. Direction is the trial direction even for frozen lanes;
    searchold is the committed direction. On round zero history is ignored.
    """
    if model.opt.solver != SolverType.CG or model.opt.noslip_iterations:
        raise NotImplementedError('cg_iteration requires CG without noslip iterations')
    cx.model = model
    grad, old, mold, previous = (fields[key] for key in _HISTORY)
    pre = _cg_precondition_gradient.emit(cx, fields['qLD'], fields['qLDiagInv'], grad)
    ordinary = _cg_signed_direction.emit(cx, grad, old, pre, mold, previous)
    first = cx.binary('lt', fields['rounds'], 1)
    direction = _cg_direction_choice.emit(cx, first, pre, ordinary)
    cx.release(first)
    cx.release(ordinary)
    trial = _solver_linesearch.emit_linesearch(cx, model, dict(fields, search=direction))
    fresh = _solver.emit_update_constraint(cx, model, dict(fields, qacc=trial['qacc']),
                                           trial['Jaref'], trial['Ma'], fields['fri'])
    cx.release(fresh.pop('active'))
    cx.release(fresh.pop('h'))
    newgrad = cx.binary('sub', trial['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', newgrad, newgrad, fresh['qfrc_constraint'])
    mag = cx.binary('mask_bits', trial['alpha'], 0x7fffffff)
    step = cx.temp(1, 1, nl.int32)
    cx.issue('le', step, mag, 0.)
    cx.issue('lt', step, step, 1)
    cx.release(mag)
    stop = step
    if mode == 'validation':
        diag = _conv.gather_static(cx, fields['M'], mass_indices(model)[2])
        stop = _cg_stop_trace.emit(cx, diag, newgrad, trial['improvement'], model.opt.tolerance)
        cx.release(diag)
    endpoint = dict(trial, **fresh, grad=newgrad, gradold=grad, Mgradold=pre, searchold=direction)
    control = _cg_zero_step_exit.emit(
        cx, fields['entry_active'], step, stop, fields['rounds'], fields['solver_niter'],
        tuple(fields[key] for key in _PHYSICAL), tuple(endpoint[key] for key in _PHYSICAL),
        iterations=model.opt.iterations, mode=mode)
    cx.release(step)
    if mode == 'validation':
        cx.release(stop)
    commit = control[0]
    outputs = dict(zip(('committed', 'next_active', 'rounds', 'solver_niter', *_PHYSICAL), control, strict=True))
    outputs['direction'] = direction
    for key in ('alpha', 'improvement', *_HISTORY, *_CACHE):
        candidate = endpoint[key]
        if not all(candidate.shape):
            outputs[key] = cx.temp(*candidate.shape)
            continue
        mask = commit
        if candidate.shape != (1, 1):
            mask = cx.temp(*candidate.shape, nl.int32)
            _solver._issue(cx, 'ls_expand', mask, commit)
        outputs[key] = cx.select(mask, candidate, fields.get(key, 0.))
        if mask != commit:
            cx.release(mask)
    for tile in (*trial.values(), *fresh.values(), newgrad, pre):
        cx.release(tile)
    return outputs


def build(m, G=1, *, mode=None):
    if mode is None:
        mode = 'training' if m.opt.tolerance == 0 else 'validation'
    return m.cache((__name__, G, mode), lambda: _build(m, G, mode))


def sbuf_bytes(m, G=1, *, mode=None):
    return build(m, G, mode=mode).sbuf_peak


def physical_bound(cx):
    """Count every allocated CG slot, including released scratch with no later reuse."""
    bound = cx.slot_bytes
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    return bound


def _build(model, group, mode):
    cx = _conv.Context(group)
    rows, dofs, cones = make_constraint_layout(model).nefc_max, model.nv, len(cone_rows(model).slots)
    sizes = dict.fromkeys(('cost', 'gauss', *_BITS[1:]), (1, 1))
    sizes.update(dict.fromkeys(('efc_D', 'efc_active', 'efc_frictionloss', 'efc_force', 'Jaref'), (rows, 1)))
    sizes.update(dict.fromkeys(('qacc', 'Ma', 'qacc_smooth', 'qfrc_smooth', 'qfrc_constraint', 'qLDiagInv', *_HISTORY),
                               (dofs, 1)))
    sizes.update(efc_J=(rows, dofs), M=(model.nC, 1), qLD=(model.nC, 1), fri=(cones, 6), u=(cones, 6), dm=(cones, 1))
    fields = {key: cx.temp(*sizes[key], nl.int32 if key in _BITS else nl.float32) for key in BINDING.reads}
    outputs = emit(cx, model, fields, mode=mode)
    sources = tuple(key for key in BINDING.reads if all(fields[key].shape))
    targets = tuple(key for key in BINDING.writes if all(outputs[key].shape))
    reads, writes = tuple(fields[key].slot for key in sources), tuple(outputs[key].slot for key in targets)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None,
               arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None,
               arg25=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for pos, slot in enumerate(reads):
            nisa.dma_copy(dst=slots[slot], src=args[pos])
        execute_ops(slots, ops)
        result = []
        for slot in writes:
            value = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            result.append(value)
        return tuple(result)

    bound = physical_bound(cx)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound, kernel,
                        tuple(shapes[slot] for slot in reads), tuple(np.int32 if key in _BITS else np.float32
                                                                     for key in sources), sources, targets)
