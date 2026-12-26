# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_island.c, src/engine/engine_forward.c, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched tree closure. group islands by width. masked stopping.
"""Frame-local Newton islands on assembled, fixed-slot constraint data."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.runtime.flags import bit, counter_index
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.types import ConstraintType, DisableBit, EqType, ObjType, SolverType, make_data_class


@dataclass(frozen=True)
class Islands:
    nisland: np.ndarray
    tree_island: np.ndarray
    dof_island: np.ndarray
    efc_island: np.ndarray


def decompose(model, data):
    """Return dense component labels, with -1 for unowned trees, dofs and slots."""
    layout = make_constraint_layout(model)
    trees = np.arange(model.ntree, dtype=np.int32)
    incident = np.logical_or.reduceat(data.efc_J != 0, model.tree_dofadr, axis=2)
    for kind, owners in ((ConstraintType.FRICTION_DOF, model.dof_treeid),
                         (ConstraintType.LIMIT_JOINT, model.dof_treeid[model.jnt_dofadr])):
        rows = layout.efc_type == kind
        incident[:, rows] = owners[layout.efc_id[rows], None] == trees
    contacts = layout.efc_type >= ConstraintType.CONTACT_FRICTIONLESS
    geoms = data.contact_geom[:, layout.efc_id[contacts]]
    endpoints = model.body_treeid[model.geom_bodyid[geoms]]
    incident[:, contacts] = (endpoints[..., None] == trees).any(axis=2)
    for index, kind in enumerate(model.eq_type):
        if kind not in (EqType.CONNECT, EqType.WELD):
            continue
        bodies = np.array([model.eq_obj1id[index], model.eq_obj2id[index]])
        if model.eq_objtype[index] == ObjType.SITE:
            bodies = model.site_bodyid[bodies]
        rows = (layout.efc_type == ConstraintType.EQUALITY) & (layout.efc_id == index)
        incident[:, rows] = np.isin(trees, model.body_treeid[bodies])
    incident &= data.efc_active[..., None]
    if not np.array_equal(incident.any(axis=2), data.efc_active):
        raise ValueError('active constraint without a dynamic tree')
    connected = incident.swapaxes(1, 2) @ incident
    for tree in trees:
        connected |= connected[:, :, tree, None] & connected[:, None, tree, :]
    roots = np.where(connected, trees, model.ntree).min(axis=2, initial=model.ntree)
    first = roots == trees
    labels = np.cumsum(first, axis=1, dtype=np.int32) - 1
    labels = np.pad(labels, ((0, 0), (0, 1)), constant_values=-1)
    tree_island = np.take_along_axis(labels, roots, axis=1)
    efc_island = np.where(incident, tree_island[:, None], -1).max(axis=2, initial=-1)
    return Islands(first.sum(axis=1), tree_island, tree_island[:, model.dof_treeid], efc_island)


_Local = make_data_class(('M', 'qacc_smooth', 'qfrc_smooth', 'qfrc_constraint', 'efc_active', 'efc_J',
                          'efc_D', 'efc_aref', 'efc_frictionloss', 'efc_force', 'contact_friction'))


def _solve(model, data, start):
    """Newton iteration with a globally selected start and island-local stopping."""
    base = _solver.init_context(model, data, start)
    zero = np.zeros_like(base.cost)
    ctx = solve_newton.NewtonContext(**vars(base), not_spd=np.zeros(data.nenv, bool), improvement=zero, alpha=zero)
    ctx = solve_newton._direction(model, data, ctx)
    scale = 1 / np.maximum(data.M[:, mass_indices(model)[2]].sum(axis=1), 1e-15)
    tol = model.opt.tolerance

    def criteria(state):
        gradient = scale * np.linalg.norm(state.grad, axis=1)
        decrement = 0.5 * scale * np.einsum('ev,ev->e', state.grad, state.Mgrad)
        return gradient < tol, np.maximum(0, decrement) < tol

    small, certified = criteria(ctx)
    # One allowed iteration always runs, as in solve_newton and the kernel.
    done = small & certified & (model.opt.iterations != 1)
    for _ in range(model.opt.iterations):
        if done.all():
            break
        ctx = solve_newton._select(done, ctx, solve_newton.iteration(model, data, ctx))
        if tol > 0:
            small, certified = criteria(ctx)
            improvement = scale * ctx.improvement
            done |= small | certified | (ctx.alpha == 0) | ((improvement > 0) & (improvement < tol))
    return ctx, ~done & (tol > 0)


def run(model, data):
    """Solve equal-width islands in batches; solver_niter reports the longest island."""
    if (model.opt.solver != SolverType.NEWTON or model.opt.disableflags & DisableBit.ISLAND
            or model.opt.noslip_iterations):
        raise NotImplementedError('requires island-enabled Newton without noslip')
    islands = decompose(model, data)
    qacc = data.qacc_smooth.copy()
    niter = np.zeros_like(data.solver_niter)
    if not islands.nisland.any():
        return data.replace(qacc=qacc, solver_niter=niter, qfrc_constraint=np.zeros_like(qacc),
                            efc_force=np.zeros_like(data.efc_force))
    flags = data.flags.copy()
    counts = data.overflow_count.copy()
    missed = np.zeros(data.nenv, bool)
    start = data.qacc_smooth
    if not model.opt.disableflags & DisableBit.WARMSTART:
        warm = _solver.init_context(model, data, data.qacc_warmstart)
        smooth = _solver.init_context(model, data, start)
        start = np.where((warm.cost <= smooth.cost)[:, None], warm.qacc, start)

    mass = full_m(model, data)
    env, island = np.nonzero(np.arange(model.ntree) < islands.nisland[:, None])
    members = islands.dof_island[env] == island[:, None]
    widths = members.sum(axis=1)
    for width in np.unique(widths):
        group = widths == width
        lanes = env[group]
        dofs = np.nonzero(members[group])[1].reshape(-1, width)
        index = lanes[:, None], dofs
        rows = islands.efc_island[lanes] == island[group, None]
        lower, col = np.tril_indices(width)
        row = np.arange(width, dtype=np.int32)
        arrays = dict(model.arrays, M_rownnz=row + 1, M_rowadr=row * (row + 1) // 2, M_colind=col)
        local_model = replace(model, sizes=dict(model.sizes, nv=width), arrays=arrays)
        local = _Local(len(lanes), data.dtype, M=mass[lanes[:, None], dofs[:, lower], dofs[:, col]],
                       qacc_smooth=data.qacc_smooth[index], qfrc_smooth=data.qfrc_smooth[index],
                       qfrc_constraint=np.zeros_like(qacc[index]), efc_active=rows,
                       efc_J=np.take_along_axis(data.efc_J[lanes], dofs[:, None], axis=2) * rows[..., None],
                       efc_D=data.efc_D[lanes] * rows, efc_aref=data.efc_aref[lanes] * rows,
                       efc_frictionloss=data.efc_frictionloss[lanes] * rows,
                       efc_force=np.zeros_like(data.efc_force[lanes]),
                       contact_friction=data.contact_friction[lanes])
        ctx, failed = _solve(local_model, local, start[index])
        qacc[index] = ctx.qacc
        np.maximum.at(niter, lanes, ctx.solver_niter)
        np.logical_or.at(missed, lanes, failed)
        np.bitwise_or.at(flags, lanes, ctx.not_spd.astype(flags.dtype) << bit('SOLVER_NOT_SPD'))
    flags |= missed.astype(flags.dtype) << bit('SOLVER_NOT_CONVERGED')
    counts[:, counter_index('solver_not_converged')] += missed
    final = _solver.init_context(model, data, qacc)
    return data.replace(qacc=qacc, qfrc_constraint=final.qfrc_constraint, efc_force=final.efc_force,
                        solver_niter=niter, flags=flags, overflow_count=counts)
