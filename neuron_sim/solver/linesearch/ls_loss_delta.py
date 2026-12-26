# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched frictionCostDif; resident row columns.
"""Friction-loss contribution to the cost difference at a trial step."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import prim_recip
from neuron_sim.solver.core.solver_common.kernel import _Scratch

OPERATOR = Operator(
    name="ls_loss_delta",
    summary="Emitted tile operations for the friction-loss cost change along a trial step.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _endpoint(cx, residual, bound, half_bound, half_weight, loss):
    scratch = _Scratch(cx)
    op = scratch.op
    magnitude = op('abs', residual)
    inner = cx.binary('greater', bound, magnitude)
    linear = op('mul', loss, op('sub', magnitude, half_bound))
    quadratic = op('mul', residual, op('mul', half_weight, residual))
    cost = cx.select(inner, quadratic, linear)
    scratch.close()
    return cost, inner


def emit(cx, Jaref, Jv, alpha, efc_D, efc_frictionloss):
    """Borrow row columns and one step per environment; return an owned delta column."""
    if alpha.shape != (1, 1) or Jaref.shape[1] != 1 or any(
        tile.shape != Jaref.shape for tile in (Jv, efc_D, efc_frictionloss)
    ):
        raise ValueError('expected matching row columns and one step per environment')
    if not Jaref.shape[0]:
        return cx.temp(0, 1)

    scratch = _Scratch(cx)
    op = scratch.op
    nonzero = op('greater', op('abs', efc_D), op('fill', efc_D, 0.))
    inverse = scratch.keep(prim_recip.emit_recip(cx, scratch.select(nonzero, efc_D, 1e-15)))
    bound = cx.binary('mul', efc_frictionloss, inverse)
    scratch.close()

    scratch = _Scratch(cx)
    op = scratch.op
    half_bound = op('scale', bound, 0.5)
    half_weight = cx.binary('scale', efc_D, 0.5)
    candidate = cx.binary('add', Jaref, op('mul_rows', Jv, alpha))
    start_cost, start_inner = _endpoint(cx, Jaref, bound, half_bound, half_weight, efc_frictionloss)
    end_cost, end_inner = _endpoint(cx, candidate, bound, half_bound, half_weight, efc_frictionloss)
    scratch.close()
    cx.release(bound)
    result = cx.binary('sub', end_cost, start_cost)
    cx.release(start_cost)
    cx.release(end_cost)

    scratch = _Scratch(cx)
    op = scratch.op
    change = cx.binary('sub', candidate, Jaref)
    quadratic = op('mul', op('mul', half_weight, change), op('add', candidate, Jaref))
    cx.issue('copy_if', result, quadratic, op('mul', start_inner, end_inner))
    scratch.close()
    cx.release(half_weight)

    scratch = _Scratch(cx)
    op = scratch.op
    start_negative = op('lt', Jaref, 0.)
    end_negative = op('lt', candidate, 0.)
    cx.release(candidate)
    both_outer = op('lt', op('add', start_inner, end_inner), 0.5)
    same_sign = op('lt', op('abs', op('sub', start_negative, end_negative)), 0.5)
    linear = op('mul', efc_frictionloss, scratch.select(start_negative, op('neg', change), change))
    cx.issue('copy_if', result, linear, op('mul', both_outer, same_sign))
    cx.release(change)
    cx.release(start_inner)
    cx.release(end_inner)
    scratch.close()
    return result
