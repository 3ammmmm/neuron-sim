# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: masked round-end commit; resident per-lane budget and stop bits.
"""Finish a searched CG round without discarding its last accepted endpoint."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg import cg_commit_acc as _cg_commit_acc, cg_stop_trace as _cg_stop_trace
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_accept_stop",
    summary="Commit the accepted CG endpoint and decide per lane whether another round runs.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_cg_accept_stop', ('active', 'alpha', 'delta_cost', 'qacc', 'candidate',
                                     'mass_diag', 'grad', 'completed'), ('committed', 'next_active'))
execute_ops = _cg_stop_trace.execute_ops


def emit(cx, active, alpha, delta_cost, qacc, candidate, mass_diag, grad, completed, *, tolerance,
         iterations, mode='validation'):
    """Borrow selected alpha, signed cost change, post-step gradient and inclusive round count.

    candidate is the full endpoint, not a direction. Return two owned tiles;
    lower the enclosing stream with execute_ops. An inactive lane never restarts.
    """
    if mode not in ('validation', 'training'):
        raise ValueError(f'unknown CG mode: {mode}')
    if any(tile.shape != (1, 1) for tile in (active, alpha, delta_cost, completed)):
        raise ValueError('activity, line-search result and count must be per-environment scalars')
    if any(tile.shape != qacc.shape for tile in (mass_diag, grad, candidate)):
        raise ValueError('expected matching DOF columns')

    accepted = cx.temp(1, 1, nl.int32)
    cx.issue('lt', accepted, delta_cost, 0)
    cx.issue('mul', accepted, accepted, active)
    magnitude = cx.binary('mask_bits', alpha, 0x7fffffff)
    commit = cx.temp(1, 1, nl.int32)
    cx.issue('fill', commit, commit, 0)
    cx.issue('copy_if', commit, accepted, magnitude)
    cx.release(magnitude)
    cx.release(accepted)
    committed = _cg_commit_acc.emit(cx, commit, qacc, candidate)

    next_active = cx.temp(1, 1, nl.int32)
    cx.issue('lt', next_active, completed, int(iterations))
    cx.issue('mul', next_active, next_active, commit if mode == 'validation' else active)
    cx.release(commit)
    if mode == 'validation':
        gain = cx.binary('neg', delta_cost)
        stop = _cg_stop_trace.emit(cx, mass_diag, grad, gain, tolerance)
        cx.release(gain)
        zero = cx.temp(1, 1, nl.int32)
        cx.issue('fill', zero, zero, 0)
        cx.issue('copy_if', next_active, zero, stop)
        cx.release(zero)
        cx.release(stop)
    return committed, next_active


def build(m, G=1, mode='validation'):
    """Standalone tensor ports for testing; the fused solver calls emit directly."""
    cx = _conv.Context(G)
    sizes = (1, 1, 1, m.nv, m.nv, m.nv, m.nv, 1)
    ports = (nl.int32, nl.float32, nl.float32, nl.float32, nl.float32, nl.float32, nl.float32, nl.int32)
    inputs = tuple(cx.temp(size, 1, dtype) for size, dtype in zip(sizes, ports, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, tolerance=m.opt.tolerance,
                                               iterations=m.opt.iterations, mode=mode))
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(active, alpha, delta_cost, qacc, candidate, mass_diag, grad, completed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((active, alpha, delta_cost, qacc, candidate, mass_diag, grad, completed)):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], ports)
