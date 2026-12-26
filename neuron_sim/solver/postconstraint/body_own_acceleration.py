# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched, local DOF sums only.
"""Acceleration-only term of cacc for one body on resident NKI tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="body_own_acceleration",
    summary="Sum of cdof times qacc over one body's own dofs, as one angular:linear row.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, dofs, cdof, qacc):
    """Borrow (nv, 6)/(nv, 1) tiles. Return a new angular:linear row for static dofs in order."""
    total = cx.temp(1, 6)
    cx.issue("fill", total, total, 0.)
    for dof in dofs:
        axis = cdof.rows(int(dof), 1)
        acceleration = qacc.rows(int(dof), 1)
        term = cx.temp(1, 6)
        for component in range(6):
            cx.issue("mul", term.cols(component), axis.cols(component), acceleration)
        cx.issue("add", total, total, term)
        cx.release(term)
    return total
