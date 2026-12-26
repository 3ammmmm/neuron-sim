# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: staged initialization, rounds and exit.
"""A fixed schedule of independent pre-solve, commit and diagnostic kernels."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.cg import (
    cg_exit_diagnostics as _cg_exit_diagnostics,
    cg_precondition_gradient as _cg_precondition_gradient,
    cg_stop_trace as _cg_stop_trace,
    cg_box_budget_exit,
    cg_iteration,
)
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.rigid.core.factor_m import kernel as factor_m
from neuron_sim.primitives import prim_recip
from neuron_sim.solver.cg.solve_cg.static import BINDING
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import SolverType


def _leaf(name, cx, fields, outputs, rounds=1, *, fold=False):
    inputs = tuple(key for key, tile in fields.items() if all(tile.shape))
    targets = tuple(key for key, tile in outputs.items() if all(tile.shape))
    reads = tuple(fields[key].slot for key in inputs)
    writes = tuple(outputs[key].slot for key in targets)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    ops = tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None,
               arg6=None, arg7=None, arg8=None, arg9=None, arg10=None, arg11=None,
               arg12=None, arg13=None, arg14=None, arg15=None, arg16=None, arg17=None,
               arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11,
                arg12, arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21,
                arg22, arg23, arg24, arg25)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(reads):
            nisa.dma_copy(dst=slots[slot], src=args[index])

        blocks = cg_box_budget_exit._blocks(ops) if fold else ((1, ops),)

        def iteration(index):
            for count, body in blocks:
                if count == 1:
                    cg_iteration.execute_ops(slots, body)
                else:
                    cg_box_budget_exit._loop(slots, count, body)

        if rounds == 1:
            iteration(0)
        else:
            nl.fori_loop(0, rounds, iteration, unroll=False)
        result = []
        for slot in writes:
            value = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            result.append(value)
        return tuple(result)

    bound = cg_iteration.physical_bound(cx)
    return _conv.Kernel(name, tuple(fields), tuple(outputs), cx.G, cx.instructions, bound, kernel,
                        tuple(shapes[slot] for slot in reads),
                        tuple(np.int32 if types[slot] == nl.int32 else np.float32 for slot in reads), inputs, targets)


def _start(model, group, sizes, mode):
    cx = _conv.Context(group)
    cx.model = model
    empty = not sizes['efc_active'][0] or not model.nv
    keys = ('qacc_smooth', 'flags') if empty else tuple(key for key in BINDING.reads
                                                        if key not in ('flags', 'overflow_count'))
    fields = {key: cx.temp(*sizes[key], nl.int32 if key in ('efc_active', 'flags') else nl.float32) for key in keys}
    counter = cx.temp(1, 1, nl.int32)
    cx.issue('fill', counter, counter, 0)
    if empty:
        outputs = dict(qacc=fields['qacc_smooth'], solver_niter=counter)
        for key, shape in [('efc_force', sizes['efc_active']), ('qfrc_constraint', sizes['qacc_smooth'])]:
            tile = outputs[key] = cx.temp(*shape)
            if all(shape):
                cx.issue('fill', tile, tile, 0.)
        return _leaf('cg_start', cx, fields, outputs)

    state = cg_box_budget_exit._initial(cx, model, fields)
    factors = cx.temp(model.nC, 1)
    inverse = cx.temp(model.nv, 1)
    factor_m.emit_factor(cx, model, fields['M'], factors, inverse)
    if mode == 'validation':
        scratch = _solver._Scratch(cx)
        diagonal = scratch.keep(_conv.gather_static(cx, fields['M'], mass_indices(model)[2]))
        trace = scratch.keep(_solver._sum(cx, diagonal))
        floor = scratch.op('lt', trace, 1e-15)
        cx.issue('copy_if', trace, scratch.op('fill', trace, 1e-15), floor)
        pre = scratch.keep(_cg_precondition_gradient.emit(cx, factors, inverse, state['grad']))
        gap = scratch.keep(_solver._sum(cx, scratch.op('mul', state['grad'], pre)))
        cx.issue('scale', gap, gap, .5)
        cx.issue('mul', gap, gap, scratch.keep(prim_recip.emit_recip(cx, trace)))
        eligible = scratch.op('ge', gap, float(model.opt.tolerance))
        active = state['entry_active']
        cx.issue('mul', active, active, eligible)
        scratch.close()
    history = cx.temp(model.nv, 1)
    cx.issue('fill', history, history, 0.)
    return _leaf('cg_start', cx, fields, dict(state, qLD=factors, qLDiagInv=inverse, solver_niter=counter,
                                              history=history))


def _finish(model, group, sizes):
    cx = _conv.Context(group)
    keys = ('M', 'grad', 'improvement', 'committed') if model.opt.iterations else ('entry_active',)
    fields = {key: cx.temp(*sizes[key], nl.float32 if key in ('M', 'grad', 'improvement') else nl.int32)
              for key in (*keys, 'solver_niter', 'flags', 'overflow_count')}
    if model.opt.iterations:
        diagonal = _conv.gather_static(cx, fields['M'], mass_indices(model)[2])
        stop = _cg_stop_trace.emit(cx, diagonal, fields['grad'], fields['improvement'], model.opt.tolerance)
        continuing = cx.binary('lt', stop, 1)
        cx.issue('mul', continuing, continuing, fields['committed'])
    else:
        continuing = fields['entry_active']
    converged = cx.binary('lt', continuing, 1)
    _cg_exit_diagnostics.emit(cx, model, 'validation', fields['flags'], fields['overflow_count'], converged,
                              fields['solver_niter'])
    return _leaf('cg_diagnostics', cx, fields, {key: fields[key] for key in ('flags', 'overflow_count')})


def build(m, G=1):
    return _plan_and_leaves(m, G)[0]


def build_resident(model, G=1):
    from neuron_sim.solver.cg import solve_cg_resident_plan

    plan = solve_cg_resident_plan.build(model, G)
    if len(plan.steps) < 2 or plan.steps[1].target.segment != 'cg_iteration':
        return plan
    leaf = plan.steps[1].target
    rolled = model.cache((__name__, 'line_search', G), lambda: _loop_kernel(model, leaf, 1))
    if rolled is leaf:
        return plan
    return replace(plan, steps=tuple(replace(step, target=rolled) if step.target is leaf else step
                                     for step in plan.steps))


def build_loop_resident(model, G=1):
    """Keep the single-round plan's entrance and exit, carrying CG state in SBUF."""
    plan = build_resident(model, G)
    iterations = [step for step in plan.steps if step.target.segment == 'cg_iteration']
    if len(iterations) < 2:
        return plan
    first, last = iterations[0], iterations[-1]
    target = model.cache((__name__, 'loop', G), lambda: _loop_kernel(model, first.target))
    loop = replace(last, inputs=first.inputs, target=target)
    steps = (plan.steps[0], loop, *plan.steps[1 + len(iterations):])
    kept = {value for step in steps for value in step.outputs.values()}
    return replace(plan, steps=steps, values={key: plan.values[key] for key in kept}, workspace={})


def _loop_kernel(model, leaf, rounds=None):
    cx = _conv.Context(leaf.G)
    specs = dict(zip(leaf.input_names, leaf.shapes, strict=True))
    fields = {key: cx.temp(*specs.get(key, (128, leaf.G, 0, 1))[2:],
                           nl.int32 if key in cg_iteration._BITS else nl.float32)
              for key in leaf.reads}
    mode = 'training' if model.opt.tolerance == 0 else 'validation'
    outputs = cg_iteration.emit(cx, model, fields, mode=mode)
    if rounds is None:
        rounds = model.opt.iterations
    if rounds > 1:
        for key, tile in fields.items():
            source = 'next_active' if key == 'entry_active' else key
            if source in outputs and all(tile.shape):
                cx.issue('copy', tile, outputs[source])
    if rounds == 1 and all(count == 1 for count, _ in cg_box_budget_exit._blocks(tuple(cx.ops))):
        return leaf
    name = 'cg_loop' if rounds > 1 else 'cg_iteration'
    return _leaf(name, cx, fields, {key: outputs[key] for key in leaf.writes}, rounds, fold=True)


def sbuf_bytes(m, G=1):
    _, leaves = _plan_and_leaves(m, G)
    return max(leaf.sbuf_peak for leaf in leaves)


def _plan_and_leaves(m, group):
    return m.cache((__name__, group), lambda: _build(m, group))


def _build(model, group):
    if model.opt.solver != SolverType.CG or model.opt.noslip_iterations:
        raise NotImplementedError('solve_cg requires CG without noslip')
    rows = make_constraint_layout(model).nefc_max
    sizes = dict.fromkeys(('efc_D', 'efc_aref', 'efc_active', 'efc_frictionloss'), (rows, 1))
    sizes.update(dict.fromkeys(('grad', 'qacc_warmstart', 'qacc_smooth', 'qfrc_smooth'), (model.nv, 1)))
    sizes.update(dict.fromkeys(('flags', 'improvement', 'committed', 'solver_niter', 'entry_active'), (1, 1)))
    sizes.update(M=(model.nC, 1), efc_J=(rows, model.nv), overflow_count=(1, layout._counter_count(model)),
                 contact_friction=(len(make_contact_layout(model).contact_dim), 5))
    mode = 'training' if model.opt.tolerance == 0 else 'validation'
    start = _start(model, group, sizes, mode)
    budget = model.opt.iterations if rows and model.nv else 0
    iteration = cg_iteration.build(model, group, mode=mode) if budget else None
    finish = _finish(model, group, sizes) if rows and model.nv and mode == 'validation' else None

    def run(data, launch):
        padded, _ = layout.pad(data, group)
        batch = 128 * group
        chunks = {key: [] for key in BINDING.writes}
        for offset in range(0, padded.nenv, batch):
            state = {}
            for key in BINDING.reads:
                dtype = np.int32 if key in ('flags', 'overflow_count', 'efc_active') else np.float32
                array = np.ascontiguousarray(getattr(padded, key)[offset:offset + batch], dtype=dtype)
                state[key] = array.reshape(128, group, *sizes[key])
            _launch(launch, start, state)
            if iteration is not None:
                state.update(dict.fromkeys(('gradold', 'Mgradold', 'searchold'), state.pop('history')))
                state['rounds'] = state['solver_niter']
                for _ in range(budget):
                    _launch(launch, iteration, state)
                    state['entry_active'] = state['next_active']
            if finish is not None:
                _launch(launch, finish, state)
            for key, parts in chunks.items():
                host = getattr(padded, key)[offset:offset + batch]
                parts.append(state[key].reshape(host.shape) if host.size else host)
        return data.replace(**{key: np.concatenate(parts)[:data.nenv] if parts else getattr(data, key).copy()
                               for key, parts in chunks.items()})

    leaves = tuple(leaf for leaf in (start, iteration, finish) if leaf is not None)
    return _conv.LocalPlan(run), leaves


def _launch(launch, leaf, state):
    values = launch(leaf, *(state[key] for key in leaf.input_names))
    state.update(zip(leaf.output_names, values, strict=True))
