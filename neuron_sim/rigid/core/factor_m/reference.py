# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: batched sparse elimination.
"""Batched sparse L-transpose D L factorization in MuJoCo CSR storage."""

import numpy as np

from neuron_sim.rigid.core.factor_m.static import BINDING as BINDING
from neuron_sim.rigid.core.factor_m.static import diagonal_addresses, factor_levels
from neuron_sim.types import Data, EnableBit, Model


def factor(m: Model, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor any inertia-like matrix with the model's tree-sparse structure.

    Preserve input precision and storage; clamp pivots to mjMINVAL as in C's
    mj_factorI. The input is never modified.
    """
    if M.ndim != 2 or M.shape[1] != m.nC:
        raise ValueError("factor: M must have shape (nenv, nC)")
    if M.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("factor: M must be float32 or float64")
    qLD = M.copy()
    for diag, lower, lower_diag, source, multiplier, _, target in factor_levels(m):
        qLD[:, diag] = np.maximum(qLD[:, diag], M.dtype.type(1e-15))
        factors = qLD[:, lower] / qLD[:, lower_diag]
        updates = factors[:, np.searchsorted(lower, multiplier)] * qLD[:, source]
        np.subtract.at(qLD.T, target, updates.T)
        qLD[:, lower] = factors
    return qLD, np.reciprocal(qLD[:, diagonal_addresses(m)])


def run(m: Model, d: Data) -> Data:
    """Factor M without mutating the input Data or any of its arrays."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("factor_m: enableflags SLEEP (awake-DoF filtering)")
    qLD, qLDiagInv = factor(m, d.M)
    return d.replace(qLD=qLD, qLDiagInv=qLDiagInv)
