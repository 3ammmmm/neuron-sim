# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate the PrimalSearch equality row; emit operations on resident row tiles.

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ls_equality_delta",
    summary="Emitted tile operations for the cost change of one equality row along a trial step.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, Jaref, Jv, efc_D, alpha):
    """Borrow four per-environment scalars; return a caller-owned cost(alpha) - cost(0) tile."""
    if any(tile.shape != (1, 1) for tile in (Jaref, Jv, efc_D, alpha)):
        raise ValueError('expected one equality row and one trial step per environment')
    linear = cx.binary('mul', efc_D, Jaref)
    cx.issue('mul', linear, Jv, linear)
    cx.issue('mul', linear, alpha, linear)
    quadratic = cx.binary('mul', Jv, efc_D)
    cx.issue('mul', quadratic, quadratic, Jv)
    cx.issue('scale', quadratic, quadratic, 0.5)
    step_sq = cx.binary('mul', alpha, alpha)
    cx.issue('mul', quadratic, step_sq, quadratic)
    cx.release(step_sq)
    cx.issue('add', linear, quadratic, linear)
    cx.release(quadratic)
    return linear
