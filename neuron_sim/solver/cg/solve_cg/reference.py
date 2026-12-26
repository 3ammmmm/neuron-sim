# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: batched CG and cached mass factor.
"""Preconditioned CG; direction and termination from MuJoCo 4.1.0 engine_solver.c."""

from dataclasses import dataclass, fields, replace

import numpy as np

from neuron_sim.runtime.flags import bit, counter_index
from neuron_sim.solver.cg.solve_cg.static import BINDING as BINDING
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from neuron_sim.solver.core.solver_common.reference import Context, init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.types import DisableBit, SolverType


@dataclass(frozen=True)
class CGContext(Context):
    lower: np.ndarray
    scale: np.ndarray
    alpha: np.ndarray
    improvement: np.ndarray


def _select(mask, yes, no):
    values = {}
    for field in fields(no):
        left, right = getattr(yes, field.name), getattr(no, field.name)
        if left is not right:
            values[field.name] = np.where(mask.reshape((-1,) + (1,) * (left.ndim - 1)), left, right)
    return replace(no, **values)


def init(m, d):
    """Choose the cheaper initial state and prepare the first search direction."""
    if m.opt.solver != SolverType.CG or m.opt.noslip_iterations:
        raise NotImplementedError(f'solve_cg: solver={m.opt.solver}, noslip_iterations={m.opt.noslip_iterations}')
    ctx = init_context(m, d, d.qacc_smooth)
    if not m.opt.disableflags & DisableBit.WARMSTART:
        warm = init_context(m, d, d.qacc_warmstart)
        ctx = _select(d.efc_active.any(axis=1) & (warm.cost <= ctx.cost), warm, ctx)
    mass = full_m(m, d)
    lower, _ = _chol.factor(mass)
    scale = np.reciprocal(np.maximum(1e-15, np.trace(mass, axis1=1, axis2=2)))
    grad = ctx.Ma - d.qfrc_smooth - ctx.qfrc_constraint
    mgrad = _chol.solve(lower, grad)
    return replace(CGContext(**vars(ctx), lower=lower, scale=scale, alpha=np.zeros_like(scale),
                             improvement=np.zeros_like(scale)), grad=grad, Mgrad=mgrad, search=-mgrad)


def iteration(m, d, ctx):
    """Advance all environments by one line search and Hager–Zhang update."""
    fresh, alpha, delta_cost = linesearch_result(m, d, ctx)
    grad = fresh.Ma - d.qfrc_smooth - fresh.qfrc_constraint
    mgrad = _chol.solve(ctx.lower, grad)
    _, search = cg_search_direction(grad, ctx.grad, mgrad, ctx.Mgrad, ctx.search)
    return replace(fresh, grad=grad, Mgrad=mgrad, search=search,
                   alpha=alpha, improvement=-delta_cost,
                   solver_niter=ctx.solver_niter + (alpha != 0))


def _converged(m, ctx):
    improvement = ctx.scale * ctx.improvement
    gradient = ctx.scale * np.linalg.norm(ctx.grad, axis=1)
    return (ctx.alpha == 0) | ((improvement > 0) & (improvement < m.opt.tolerance)) | (gradient < m.opt.tolerance)


def run(m, d):
    ctx = init(m, d)
    gap = 0.5 * ctx.scale * np.einsum('ev,ev->e', ctx.grad, ctx.Mgrad)
    done = ~d.efc_active.any(axis=1) | (np.maximum(0, gap) < m.opt.tolerance)
    for _ in range(m.opt.iterations):
        ctx = _select(done, ctx, iteration(m, d, ctx))
        done |= _converged(m, ctx)
    failed = ~done & (m.opt.tolerance > 0)
    flags = d.flags | (failed.astype(d.flags.dtype) << bit('SOLVER_NOT_CONVERGED'))
    counts = d.overflow_count.copy()
    counts[:, counter_index('solver_not_converged')] += failed
    return d.replace(qacc=ctx.qacc, qfrc_constraint=ctx.qfrc_constraint, efc_force=ctx.efc_force,
                     solver_niter=ctx.solver_niter, flags=flags, overflow_count=counts)
