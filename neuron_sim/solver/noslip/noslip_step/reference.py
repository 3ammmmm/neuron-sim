# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched fixed-slot sweeps.
"""Monolithic NoSlip post-pass on solved row forces, before integration."""

# QCQP from mujoco/src/engine/engine_util_solve.c (MuJoCo 4.1.0), using batched Cholesky solves.

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from neuron_sim.solver.noslip.noslip_step.static import BINDING as BINDING
from neuron_sim.solver.noslip.noslip_step.static import friction_blocks


def _mul(matrix, vector):
    return np.einsum('eij,ej->ei', matrix, vector)


def _elliptic(block, bias, mu, normal):
    """Minimize the tangential quadratic inside the fixed-normal ellipsoid."""
    scaled = block * mu[:, :, None] * mu[:, None, :]
    rhs = -bias * mu
    identity = np.eye(mu.shape[1], dtype=mu.dtype)
    multiplier = np.zeros_like(normal)
    moving = normal >= 1e-15
    for _ in range(20):
        lower, failed = _chol.factor(scaled + multiplier[:, None, None] * identity)
        pivots = lower.diagonal(axis1=1, axis2=2) ** 2
        if mu.shape[1] <= 3:
            failed |= pivots.prod(axis=1) < 1e-10
        else:
            failed |= (pivots < 1e-10).any(axis=1)
        lower = np.where(failed[:, None, None], identity, lower)
        trial = _chol.solve(lower, rhs)
        trial = np.where((failed | (normal < 1e-15))[:, None], 0, trial)
        norm2 = (trial * trial).sum(axis=1)
        excess = norm2 - normal**2
        slope = 2 * (trial * _chol.solve(lower, trial)).sum(axis=1)
        delta = excess / np.where(slope > 0, slope, 1)
        moving &= ~failed & (excess >= 1e-10) & (delta >= 1e-10)
        multiplier += np.where(moving, delta, 0)
    scale = np.sqrt(normal**2 / np.maximum(norm2, 1e-15))
    return trial * mu * np.where(multiplier > 0, scale, 1)[:, None]


def _pyramid(block, bias, old):
    mid = 0.5 * old.sum(axis=1)
    curvature = block[:, 0, 0] + block[:, 1, 1] - block[:, 0, 1] - block[:, 1, 0]
    linear = mid * (block[:, 0, 0] - block[:, 1, 1]) + bias[:, 0] - bias[:, 1]
    usable = curvature >= 1e-15
    offset = np.clip(np.where(usable, -linear, 0) / np.where(usable, curvature, 1), -mid, mid)
    return np.stack((mid + offset, mid - offset), axis=1)


def run(m, d):
    """Apply NoSlip to the current frame, using the same mass factors as qacc_smooth."""
    iterations = m.opt.noslip_iterations
    if iterations < 0:
        raise ValueError('noslip_iterations must be nonnegative')
    if not iterations or not d.efc_force.shape[1]:
        return d

    active = d.efc_active
    jacobian = np.where(active[..., None], d.efc_J, 0)
    force = np.where(active, d.efc_force, 0)
    response = solve_m.solve(m, d.qLD, d.qLDiagInv, jacobian)
    matrix = jacobian @ response.swapaxes(1, 2)
    bias = _mul(jacobian, d.qacc_smooth) - np.where(active, d.efc_aref, 0)
    trace = d.M[:, mass_indices(m)[2]].sum(axis=1)
    initial = 0.5 * (force**2 / np.where(active & (d.efc_D > 0), d.efc_D, 1)).sum(axis=1)
    present = active.any(axis=1)
    running = present.copy()
    niter = d.solver_niter.copy()
    blocks = tuple(friction_blocks(m))
    for iteration in range(iterations):
        improvement = initial.copy() if iteration == 0 else np.zeros_like(initial)
        for rows, normal, slot in blocks:
            valid = running & active[:, rows].all(axis=1)
            old = force[:, rows]
            block = matrix[:, rows, rows]
            residual = bias[:, rows] + _mul(matrix[:, rows], force)
            if slot is None:
                diagonal = np.maximum(block[:, 0, 0], 1e-15)
                loss = d.efc_frictionloss[:, rows]
                trial = np.clip(old - residual / diagonal[:, None], -loss, loss)
                delta = (trial - old)[:, 0]
                change = delta * (0.5 * delta * diagonal + residual[:, 0])
            else:
                local = residual - _mul(block, old)
                if normal is None:
                    trial = _pyramid(block, local, old)
                else:
                    valid &= active[:, normal]
                    mu = np.where(valid[:, None], d.contact_friction[:, slot, :old.shape[1]], 0)
                    trial = _elliptic(block, local, mu, force[:, normal])
                delta = trial - old
                change = (delta * (0.5 * _mul(block, delta) + residual)).sum(axis=1)
                valid &= change <= 1e-10
            force[:, rows] = np.where(valid[:, None], trial, old)
            improvement -= np.where(valid, change, 0)
        niter += running
        running &= improvement / np.maximum(trace, 1e-15) >= m.opt.noslip_tolerance

    generalized = final_generalized_force(force, active, jacobian)
    acceleration = d.qacc_smooth + solve_m.solve(m, d.qLD, d.qLDiagInv, generalized)
    return d.replace(efc_force=np.where(present[:, None], force, d.efc_force), solver_niter=niter,
                     qfrc_constraint=np.where(present[:, None], generalized, d.qfrc_constraint),
                     qacc=np.where(present[:, None], acceleration, d.qacc))
