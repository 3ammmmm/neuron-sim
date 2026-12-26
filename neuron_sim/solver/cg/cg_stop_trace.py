# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident CG termination tiles. reduce original diagonal in SBUF.
"""CG termination after a selected step, without islands or state writeback."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.primitives import prim_recip

OPERATOR = Operator(
    name="cg_stop_trace",
    summary="CG termination bit after a selected step from the gradient norm and the step improvement.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def execute_ops(slots, ops, lower=_solver.execute_ops):
    for op, dest, left, right in ops:
        if op == 'cg_sqrt':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.power, engine=nisa.engine.gpsimd)
        else:
            lower(slots, ((op, dest, left, right),))


def _norm(cx, grad):
    if not grad.shape[0]:
        return _solver._sum(cx, grad)
    squares = cx.binary('mul', grad, grad)
    total = _solver._sum(cx, squares)
    cx.release(squares)
    norm = cx.temp(1, 1)
    half = cx.binary('fill', total, .5)
    cx.ops.append(('cg_sqrt', norm.ref(), total.ref(), half.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(half)
    cx.release(total)
    return norm


def emit(cx, mass_diag, grad, improvement, tolerance):
    """Borrow (nv, 1) columns and unscaled LS gain (1, 1); return an owned float32 0/1 tile.

    tolerance is the static solver option. Lower the caller's stream with this module's execute_ops.
    """
    if grad.shape != mass_diag.shape or grad.shape[1] != 1 or improvement.shape != (1, 1):
        raise ValueError('expected matching mass/gradient columns and a scalar step improvement')
    denominator = _solver._sum(cx, mass_diag)
    below_floor = cx.binary('lt', denominator, 1e-15)
    floor = cx.binary('fill', denominator, 1e-15)
    cx.issue('copy_if', denominator, floor, below_floor)
    cx.release(floor)
    cx.release(below_floor)
    scale = prim_recip.emit_recip(cx, denominator, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    cx.release(denominator)

    norm = _norm(cx, grad)
    cx.issue('mul', norm, norm, scale)
    grad_stop = cx.binary('lt', norm, float(tolerance))
    cx.release(norm)
    gain = cx.binary('mul', improvement, scale)
    cx.release(scale)
    small = cx.binary('lt', gain, float(tolerance))
    zero = cx.binary('fill', gain, 0.)
    positive = cx.binary('greater', gain, zero)
    cx.release(zero)
    cx.release(gain)
    cx.issue('mul', small, small, positive)
    cx.release(positive)
    cx.issue('copy_if', grad_stop, small, small)
    cx.release(small)
    return grad_stop
