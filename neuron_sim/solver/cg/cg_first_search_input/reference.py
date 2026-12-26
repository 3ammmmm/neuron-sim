# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched mass solve and padded Jv.
"""First mass-preconditioned CG direction and its constraint-row slopes."""

from dataclasses import replace

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m


def cg_first_search_input(model, data, qacc):
    """Return (context, Jv) at the already selected qacc, without taking a step."""
    ctx = init_context(model, data, qacc)
    grad = ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint
    lower, failed = _chol.factor(full_m(model, data))
    if failed.any():
        raise ValueError('CG requires a positive definite mass matrix')
    mgrad = _chol.solve(lower, grad)
    ctx = replace(ctx, grad=grad, Mgrad=mgrad, search=-mgrad)
    return ctx, search_row_slope(data.efc_J, data.efc_active, ctx.search)
