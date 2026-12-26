# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched Hessians and masked iteration. masked mj_solPrimal stopping.
"""Dense port of MJX solve and _update_gradient on static constraint rows.

As in MuJoCo 4.1.0 engine_solver.c, the improvement belongs to the selected
line-search step, not to the rounded absolute costs of successive contexts.
"""

from dataclasses import dataclass, fields, replace

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.runtime.flags import bit, counter_index
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from neuron_sim.solver.newton.solve_newton.static import BINDING as BINDING
from neuron_sim.types import DisableBit, SolverType


@dataclass(frozen=True)
class NewtonContext(_solver.Context):
    not_spd: np.ndarray
    improvement: np.ndarray
    alpha: np.ndarray


def _select(mask, yes, no):
    def select(value, other):
        return np.where(mask.reshape((-1,) + (1,) * (value.ndim - 1)), value, other)

    return type(yes)(*(select(getattr(yes, field.name), getattr(no, field.name)) for field in fields(yes)))


def _direction(m, d, ctx):
    jac = d.efc_J
    weighted = jac * (d.efc_D * ctx.active)[..., None]
    cones = cone_rows(m)
    if cones.slots.size:
        rows = jac[:, cones.rows]
        weighted[:, cones.rows[cones.valid]] += (ctx.h @ rows)[:, cones.valid]
    hessian = full_m(m, d) + jac.swapaxes(1, 2) @ weighted
    lower, failed = _chol.factor((hessian + hessian.swapaxes(1, 2)) * 0.5)
    grad = ctx.Ma - d.qfrc_smooth - ctx.qfrc_constraint
    mgrad = _chol.solve(lower, grad)
    return replace(ctx, grad=grad, Mgrad=mgrad, search=-mgrad, not_spd=ctx.not_spd | failed)


def init(m, d):
    if m.opt.solver != SolverType.NEWTON:
        raise NotImplementedError(f'unsupported solver: {m.opt.solver}')
    ctx = _solver.init_context(m, d, d.qacc_smooth)
    if not m.opt.disableflags & DisableBit.WARMSTART:
        warm = _solver.init_context(m, d, d.qacc_warmstart)
        ctx = _select(warm.cost < ctx.cost, warm, ctx)
    return _direction(m, d, NewtonContext(**vars(ctx), not_spd=np.zeros(d.nenv, dtype=bool),
                                          improvement=np.zeros_like(ctx.cost), alpha=np.zeros_like(ctx.cost)))


def iteration(m, d, ctx):
    accepted, alpha, cost_change = linesearch_result(m, d, ctx)
    counted = (alpha != 0) | (m.opt.tolerance == 0) | (m.opt.iterations == 1)
    return replace(_direction(m, d, accepted), solver_niter=ctx.solver_niter + counted,
                   improvement=-cost_change, alpha=alpha)


def run(m, d):
    ctx = init(m, d)
    scale = 1 / np.maximum(d.M[:, mass_indices(m)[2]].sum(axis=1), 1e-15)
    tol = m.opt.tolerance

    def gradient_small(ctx):
        return scale * np.linalg.norm(ctx.grad, axis=1) < tol

    def decrement_small(ctx):
        return np.maximum(0, 0.5 * scale * np.einsum('ev,ev->e', ctx.grad, ctx.Mgrad)) < tol

    training = tol == 0
    done = gradient_small(ctx) & decrement_small(ctx) & (m.opt.iterations != 1)
    for _ in range(m.opt.iterations):
        if training:
            ctx = iteration(m, d, ctx)
            continue
        if done.all():
            break
        ctx = _select(done, ctx, iteration(m, d, ctx))
        improvement = scale * ctx.improvement
        done |= (ctx.alpha == 0) | ((improvement > 0) & (improvement < tol))
        done |= gradient_small(ctx) | decrement_small(ctx)
    missed = ~done & (m.opt.tolerance > 0)
    flags = d.flags | (missed.astype(d.flags.dtype) << bit('SOLVER_NOT_CONVERGED'))
    flags |= ctx.not_spd.astype(d.flags.dtype) << bit('SOLVER_NOT_SPD')
    counts = d.overflow_count.copy()
    counts[:, counter_index('solver_not_converged')] += missed
    jar = np.einsum('erv,ev->er', d.efc_J, ctx.qacc) - d.efc_aref
    ctx = _solver.update_constraint(m, d, replace(ctx, Jaref=jar))
    return d.replace(qacc=ctx.qacc, qfrc_constraint=ctx.qfrc_constraint, efc_force=ctx.efc_force,
                     solver_niter=ctx.solver_niter, flags=flags, overflow_count=counts)
