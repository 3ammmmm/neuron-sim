# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch axis and fixed masked iterations; single middle-zone trial.
"""Relative row cost for one active three-row elliptic contact, both endpoints in the middle zone."""
# Shifted costs ported from MuJoCo 4.1.0 src/engine/engine_solver.c (PrimalPrepare, PrimalEval, PrimalSearch).

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.solver.core.solver_common.kernel import _Scratch

OPERATOR = Operator(
    name="elliptic_trial_delta",
    summary="Relative row cost of one three-row elliptic contact with both endpoints in the middle zone.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, Jaref, Jv, friction, mu, efc_D, alpha):
    """Borrow columns (normal first), two tangent coefficients and three scalar tiles; return an owned delta."""
    if Jaref.shape != (3, 1) or Jv.shape != Jaref.shape or friction.shape != (2, 1):
        raise ValueError('expected one normal and two tangents')
    if any(tile.shape != (1, 1) for tile in (mu, efc_D, alpha)):
        raise ValueError('expected scalar mu, normal efc_D and trial step')
    scratch = _Scratch(cx)
    op = scratch.op

    def sum_pair(pair):
        return op('add', pair.rows(0, 1), pair.rows(1, 1))

    def length(tangent):
        squared = sum_pair(op('mul', tangent, tangent))
        return op('mul', squared, scratch.keep(prim_rsqrt.emit_rsqrt(cx, squared)))

    displacement = op('mul_rows', Jv, alpha)
    start = op('mul', friction, Jaref.rows(1, 2))
    change = op('mul', friction, displacement.rows(1, 2))
    end = op('add', start, change)
    length0 = length(start)
    length_sum = op('add', length0, length(end))
    squared_change = sum_pair(op('mul', change, op('add', start, end)))
    length_change = op('mul', squared_change, scratch.keep(prim_recip.emit_recip(cx, length_sum)))
    gap = op('sub', Jaref.rows(0, 1), length0)
    gap_change = op('sub', displacement.rows(0, 1), length_change)
    gap_squared_change = op('mul', gap_change, op('add', op('scale', gap, 2.), gap_change))
    mu2 = op('mul', mu, mu)
    denom = op('mul', mu2, op('offset', mu2, 1.))
    safe = scratch.select(op('ge', denom, 1e-15), denom, 1e-15)
    factor = op('mul', op('scale', efc_D, 0.5), op('mul', mu2, scratch.keep(prim_recip.emit_recip(cx, safe))))
    result = cx.binary('mul', factor, gap_squared_change)
    scratch.close()
    return result
