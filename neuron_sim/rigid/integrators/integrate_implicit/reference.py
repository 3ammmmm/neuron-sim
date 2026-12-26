# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: C sparse factors and free-body solve.
"""C-compatible implicitfast integration, including standalone free-body blocks."""

import numpy as np

from neuron_sim.rigid.integrators.integrate_implicit.static import BINDING as BINDING
from neuron_sim.rigid.integrators.integrate_implicit.static import implicit_muscles, implicit_tables
from neuron_sim.rigid.integrators import deriv as _deriv
from neuron_sim.rigid.core.factor_m import reference as factor_m
from neuron_sim.actuation.core.implicit_muscle_velocity import reference as implicit_muscle_velocity
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.rigid.integrators.integrate_euler.reference import advance
from neuron_sim.types import Data, IntegratorType, Model


def _cross_matrix(vector):
    return np.swapaxes(np.cross(vector[..., None, :], np.eye(3, dtype=vector.dtype)), -1, -2)


def _free_bias(d, body, dofs):
    crb = d.crb[:, body]
    mass = crb[:, 9, None, None]
    inertia = np.stack((crb[:, 0], crb[:, 3], crb[:, 4], crb[:, 3], crb[:, 1], crb[:, 5],
                        crb[:, 4], crb[:, 5], crb[:, 2]), axis=-1).reshape(-1, 3, 3)
    rotation = d.xmat[:, body].reshape(-1, 3, 3)
    offset = d.subtree_com[:, body] - d.xpos[:, body]
    omega = np.einsum("eij,ej->ei", rotation, d.qvel[:, dofs[3:]])
    momentum = np.einsum("eij,ej->ei", inertia, omega)
    cross_omega, cross_offset = _cross_matrix(omega), _cross_matrix(offset)
    kernel = _cross_matrix(np.cross(omega, offset)) + cross_omega @ cross_offset
    torque = -mass * (cross_offset @ kernel) + cross_omega @ inertia - _cross_matrix(momentum)
    bias = np.zeros((d.nenv, 6, 6), dtype=d.dtype)
    bias[:, :3, 3:] = -mass * (kernel @ rotation)
    bias[:, 3:, 3:] = np.swapaxes(rotation, -1, -2) @ torque @ rotation
    return bias


def _solve_free(matrix, force, fallback):
    """Batched pivoted LU6; C retains the sparse answer when a pivot is too small."""
    factors, solution = matrix.copy(), force.copy()
    environments = np.arange(matrix.shape[0])
    valid = np.ones(matrix.shape[0], dtype=bool)
    minimum = matrix.dtype.type(1e-15)
    for column in range(6):
        pivot = column + np.argmax(np.abs(factors[:, column:, column]), axis=-1)
        row = factors[:, column].copy()
        factors[:, column] = factors[environments, pivot]
        factors[environments, pivot] = row
        value = solution[:, column].copy()
        solution[:, column] = solution[environments, pivot]
        solution[environments, pivot] = value
        diagonal = factors[:, column, column]
        valid &= np.abs(diagonal) >= minimum
        inverse = 1 / np.where(np.abs(diagonal) >= minimum, diagonal, 1)
        factors[:, column + 1:, column] *= inverse[:, None]
        factors[:, column + 1:, column + 1:] -= (
            factors[:, column + 1:, column, None] * factors[:, None, column, column + 1:]
        )
    for row in range(1, 6):
        solution[:, row] -= np.sum(factors[:, row, :row] * solution[:, :row], axis=-1)
    for row in reversed(range(6)):
        solution[:, row] -= np.sum(factors[:, row, row + 1:] * solution[:, row + 1:], axis=-1)
        diagonal = factors[:, row, row]
        solution[:, row] /= np.where(np.abs(diagonal) >= minimum, diagonal, 1)
    return np.where(valid[:, None], solution, fallback)


def deriv_smooth_vel(m: Model, d: Data) -> np.ndarray:
    derivative = _deriv.deriv_smooth_vel(m, d)
    if implicit_muscles(m):
        rows = implicit_tables(m)[0]
        _, muscle = implicit_muscle_velocity.run(m, d)
        derivative += muscle[:, rows, m.D_colind]
    return derivative


def run(m: Model, d: Data) -> Data:
    """Solve in M sparsity, overwrite standalone free blocks, then advance."""
    if m.opt.integrator != IntegratorType.IMPLICITFAST:
        raise NotImplementedError("integrate_implicit: requires IMPLICITFAST")
    _, _, _, blocks = implicit_tables(m)
    qDeriv = deriv_smooth_vel(m, d)
    timestep = d.dtype.type(m.opt.timestep)
    inertia = d.M - timestep * qDeriv[:, m.mapD2M]
    for _, _, addresses, _, _, _, _, _ in blocks:
        inertia[:, addresses] = d.M[:, addresses]
    qLD, qLDiagInv = factor_m.factor(m, inertia)
    force = d.qfrc_smooth + d.qfrc_constraint
    qacc = solve_m.solve(m, qLD, qLDiagInv, force)
    for body, dofs, addresses, rows, cols, deriv_addresses, deriv_rows, deriv_cols in blocks:
        local = np.zeros((d.nenv, 6, 6), dtype=d.dtype)
        local[:, rows, cols] = d.M[:, addresses]
        local[:, cols, rows] = d.M[:, addresses]
        local[:, deriv_rows, deriv_cols] -= timestep * qDeriv[:, deriv_addresses]
        local += timestep * _free_bias(d, body, dofs)
        qacc[:, dofs] = _solve_free(local, force[:, dofs], qacc[:, dofs])
    return advance(m, d, qacc, d.act_dot)
