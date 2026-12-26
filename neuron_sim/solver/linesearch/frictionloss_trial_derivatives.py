# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: PrimalEvalFriction per-row slopes; resident row tiles.
"""Directional friction-loss derivatives at the trial residual."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import prim_recip
from neuron_sim.solver.core.solver_common.kernel import _Scratch

OPERATOR = Operator(
    name="frictionloss_trial_derivatives",
    summary="Directional friction-loss slope and curvature at the line-search trial residual.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, Jaref, Jv, alpha, efc_D, efc_frictionloss):
    """Borrow row columns and one step per environment; return owned slope and curvature columns."""
    if alpha.shape != (1, 1) or Jaref.shape[1] != 1 or any(
        tile.shape != Jaref.shape for tile in (Jv, efc_D, efc_frictionloss)
    ):
        raise ValueError('expected matching row columns and one step per environment')
    if not Jaref.shape[0]:
        return cx.temp(0, 1), cx.temp(0, 1)

    scratch = _Scratch(cx)
    op = scratch.op
    nonzero = op('greater', op('abs', efc_D), op('fill', efc_D, 0.))
    inverse = scratch.keep(prim_recip.emit_recip(cx, scratch.select(nonzero, efc_D, 1e-15)))
    bound = cx.binary('mul', efc_frictionloss, inverse)
    scratch.close()

    scratch = _Scratch(cx)
    op = scratch.op
    trial = op('add', Jaref, op('mul_rows', Jv, alpha))
    inside = op('greater', bound, op('abs', trial))
    above_lower = op('greater', trial, op('neg', bound))
    cx.release(bound)
    linear = scratch.select(above_lower, efc_frictionloss, op('neg', efc_frictionloss))
    gradient = scratch.select(inside, op('mul', efc_D, trial), linear)
    slope = cx.binary('mul', gradient, Jv)
    curvature = cx.select(inside, op('mul', op('mul', efc_D, Jv), Jv), 0.)
    scratch.close()
    return slope, curvature
