# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: batch axis and static masked rows.
"""Primal solver state and constraint objective shared by CG and Newton."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.types import SolverType


@dataclass(frozen=True)
class Context:
    qacc: np.ndarray
    qfrc_constraint: np.ndarray
    Jaref: np.ndarray
    efc_force: np.ndarray
    Ma: np.ndarray
    grad: np.ndarray
    Mgrad: np.ndarray
    search: np.ndarray
    gauss: np.ndarray
    cost: np.ndarray
    prev_cost: np.ndarray
    solver_niter: np.ndarray
    active: np.ndarray
    fri: np.ndarray
    dm: np.ndarray
    u: np.ndarray
    h: np.ndarray


def init_context(m, d, qacc):
    cones = cone_rows(m)
    friction = d.contact_friction[:, cones.slots]
    mu = friction[..., :1] / np.sqrt(np.asarray(m.opt.impratio, dtype=qacc.dtype))
    fri = np.where(cones.valid, np.concatenate((mu, friction), axis=-1), 0)
    jar = np.einsum('erv,ev->er', d.efc_J, qacc) - d.efc_aref
    scalar = np.zeros(qacc.shape[0], dtype=qacc.dtype)
    ctx = Context(qacc=qacc, qfrc_constraint=d.qfrc_constraint, Jaref=jar, efc_force=d.efc_force,
                  Ma=mul_m(m, d, qacc), grad=np.zeros_like(qacc), Mgrad=np.zeros_like(qacc),
                  search=np.zeros_like(qacc), gauss=scalar, cost=np.full_like(scalar, np.inf),
                  prev_cost=scalar, solver_niter=np.zeros_like(scalar, dtype=np.int32), active=d.efc_active,
                  fri=fri, dm=np.zeros_like(mu[..., 0]), u=np.zeros_like(fri), h=scalar)
    return update_constraint(m, d, ctx)


def update_constraint(m, d, ctx):
    layout = make_constraint_layout(m)
    cones = cone_rows(m)
    jar = np.where(d.efc_active, ctx.Jaref, 0)
    active = (jar < 0) & d.efc_active
    active[:, :layout.ne] = d.efc_active[:, :layout.ne]
    loss_rows = slice(layout.ne, layout.ne + layout.nf)
    loss = d.efc_frictionloss[:, loss_rows]
    mass = d.efc_D[:, loss_rows]
    residual = jar[:, loss_rows]
    bound = loss / np.where(mass != 0, mass, 1e-15)
    linear = (np.abs(residual) >= bound) & d.efc_active[:, loss_rows]
    active[:, loss_rows] = ~linear & d.efc_active[:, loss_rows]
    cost = np.where(linear, loss * (np.abs(residual) - 0.5 * bound), 0).sum(axis=1)

    dm, u, h = ctx.dm, ctx.u, ctx.h
    if cones.slots.size:
        rows = cones.rows
        fri = ctx.fri
        u = jar[:, rows] * fri
        normal, mu = u[..., 0], fri[..., 0]
        tangent = np.linalg.norm(u[..., 1:], axis=-1)
        bottom = ((tangent == 0) & (normal < 0)) | ((tangent > 0) & (mu * normal + tangent <= 0))
        middle = (tangent > 0) & (normal < mu * tangent) & (mu * normal + tangent > 0) & d.efc_active[:, rows[:, 0]]
        dest = rows[cones.valid]
        active[:, dest] = np.broadcast_to(bottom[..., None], u.shape)[:, cones.valid] & d.efc_active[:, dest]
        dm = d.efc_D[:, rows[:, 0]] / np.maximum(mu**2 * (1 + mu**2), 1e-15)
        delta = np.where(middle, normal - mu * tangent, 0)
        cost += (0.5 * dm * delta**2).sum(axis=1)
        safe_norm = np.where(middle, tangent, 1)
        unit = np.where(middle[..., None], u[..., 1:], 0) / safe_norm[..., None]
        normal_force = -dm * delta * mu
        tangent_force = -normal_force[..., None] * unit * fri[..., 1:]
        projected = np.concatenate((normal_force[..., None], tangent_force), axis=-1)
        if m.opt.solver == SolverType.NEWTON:
            ratio = np.where(middle, mu * normal, 0) / safe_norm
            h = np.empty((*u.shape, 6), dtype=u.dtype)
            h[..., 1:, 1:] = (ratio[..., None, None] * unit[..., :, None] * unit[..., None, :]
                              + (mu**2 - ratio)[..., None, None] * np.eye(5, dtype=u.dtype))
            h[..., 0, 1:] = h[..., 1:, 0] = -mu[..., None] * unit
            h[..., 0, 0] = 1
            h *= np.where(middle, dm, 0)[..., None, None] * fri[..., :, None] * fri[..., None, :]

    quadratic = np.where(active, jar, 0)
    force = -d.efc_D * quadratic
    cost -= 0.5 * (force * quadratic).sum(axis=1)
    force[:, loss_rows] += np.where(linear, -np.sign(residual) * loss, 0)
    if cones.slots.size:
        force[:, dest] += np.where(d.efc_active[:, dest], projected[:, cones.valid], 0)
    qfrc = np.einsum('erv,er->ev', d.efc_J, force)
    gauss = 0.5 * np.einsum('ev,ev->e', ctx.Ma - d.qfrc_smooth, ctx.qacc - d.qacc_smooth)
    return replace(ctx, qfrc_constraint=qfrc, efc_force=force, active=active, gauss=gauss,
                   cost=cost + gauss, prev_cost=ctx.cost, dm=dm, u=u, h=h)


def rescale(m, value):
    return value / (float(m.stat['meaninertia']) * max(1, m.nv))
