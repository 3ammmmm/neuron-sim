"""Fixed-budget block PGS for frictionless contact patches."""

from itertools import combinations

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def _solve(matrix, bias, live):
    """Find the first independent support satisfying normal complementarity."""
    impulse = np.zeros_like(bias)
    pending = np.any(live & (bias < 0), axis=1)
    width = bias.shape[1]
    eps = np.finfo(bias.dtype).eps
    for size in range(1, width + 1):
        for support in combinations(range(width), size):
            env = np.flatnonzero(pending & live[:, support].all(axis=1))
            if not env.size:
                continue
            columns = matrix[env][:, :, support]
            principal = columns[:, support, :]
            rhs = -bias[env][:, support]
            if size == 1:
                trial = rhs / principal[:, 0]
            else:
                lower, failed = _chol.factor(principal)
                pivots = lower.diagonal(axis1=1, axis2=2) ** 2
                independent = ~failed & (pivots > eps * principal.diagonal(axis1=1, axis2=2)).all(axis=1)
                env = env[independent]
                columns = columns[independent]
                trial = _chol.solve(lower[independent], rhs[independent])
            terms = columns * trial[:, None, :]
            residual = bias[env] + terms.sum(axis=2)
            scale = np.abs(bias[env]) + np.abs(terms).sum(axis=2)
            feasible = ~live[env] | (residual >= -size * eps * scale)
            feasible[:, support] = True
            accept = (trial > 0).all(axis=1) & feasible.all(axis=1)
            impulse[env[accept, None], support] = trial[accept]
            pending[env[accept]] = False
        if not pending.any():
            return impulse
    if pending.any():
        raise ValueError('no feasible independent normal support')
    return impulse


def pgs_normal_patch(body_id, normal, arm, valid, cvel, inv_mass, inv_inertia, iterations):
    """Return normal impulse, exit cvel, positive-impulse mask and raw exit speed.

    valid and row outputs are (E,P,R): environments, patches and a small
    fixed row capacity (support search is exponential in R). body_id adds
    two endpoints, arm adds (2,3) world offsets from their COMs and normal
    adds a world unit vector pointing from first to second. Free cvel (E,B,6)
    is angular then linear; inv_mass (E,B) and world inv_inertia (E,B,3,3)
    are zero for prescribed bodies. All floats share precision.

    Start at zero and replace each patch's total impulse in ascending order
    each round. Prefer smaller supports, then earlier slots, for ties. Invalid
    and zero-response rows have zero outputs. Other residuals are signed
    second-minus-first point speeds after the entire final sweep.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    jac = np.zeros((*valid.shape, *cvel.shape[1:]), dtype=cvel.dtype)
    slots = np.nonzero(valid)
    for side, sign in enumerate((-1, 1)):
        bodies = (*slots, body_id[slots][:, side])
        linear = sign * normal[slots]
        jac[bodies] += np.concatenate((np.cross(arm[slots][:, side], linear), linear), axis=1)
    response = np.empty_like(jac)
    response[..., :3] = np.einsum('ebij,eprbj->eprbi', inv_inertia, jac[..., :3])
    response[..., 3:] = inv_mass[:, None, None, :, None] * jac[..., 3:]
    matrix = np.einsum('eprbi,epsbi->eprs', jac, response)
    live = valid & (matrix.diagonal(axis1=2, axis2=3) > 0)
    impulse = np.zeros(valid.shape, dtype=cvel.dtype)
    velocity = cvel.copy()
    for _ in range(iterations):
        for patch in range(valid.shape[1]):
            block = matrix[:, patch]
            old = impulse[:, patch]
            speed = np.einsum('erbi,ebi->er', jac[:, patch], velocity)
            bias = speed - np.einsum('ers,es->er', block, old)
            new = _solve(block, bias, live[:, patch])
            velocity += np.einsum('erbi,er->ebi', response[:, patch], new - old)
            impulse[:, patch] = new
    fixed = (inv_mass == 0) & ~inv_inertia.any(axis=(-2, -1))
    velocity[fixed] = cvel[fixed]
    residual = np.einsum('eprbi,ebi->epr', jac, velocity)
    return impulse, velocity, impulse > 0, np.where(live, residual, 0)
