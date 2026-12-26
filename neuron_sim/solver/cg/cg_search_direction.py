# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis.
"""Hager-Zhang update for the primal CG solver."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_search_direction",
    summary="Hager-Zhang coefficient and next search direction of the primal CG solver.",
    reference=("cg_search_direction",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(left, right):
    return (left * right).sum(axis=1)


def cg_search_direction(grad, gradold, Mgrad, Mgradold, search):
    """Return beta (nenv,) and new search (nenv, nv) from five like-typed (nenv, nv) arrays."""
    graddif = grad - gradold
    Mgraddif = Mgrad - Mgradold
    dy = _dot(search, graddif)
    restart = dy < 1e-15
    denom = np.where(restart, 1, dy)
    beta_hz = (_dot(graddif, Mgrad) - 2 * (_dot(graddif, Mgraddif) / denom) * _dot(search, grad)) / denom
    d_norm = np.sqrt(_dot(search, search))
    grad_norm = np.sqrt(_dot(grad, grad))
    eta_k = -1 / np.maximum(1e-15, d_norm * np.minimum(0.01, grad_norm))
    beta = np.where(restart, 0, np.maximum(eta_k, beta_hz))
    return beta, -Mgrad + beta[:, None] * search
