# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: batched sparse NumPy substitution.
"""Batched sparse solves with MuJoCo CSR L-transpose D L factors."""
# CSR traversal and dot order from src/engine/engine_core_smooth.c and src/engine/engine_util_sparse.h (MuJoCo 4.1.0).

import numpy as np

from neuron_sim.rigid.core.solve_m.static import BINDING as BINDING
from neuron_sim.types import Data, EnableBit, Model


def _dot_row(terms):
    """MuJoCo's four-lane sparse dot, followed by the scalar tail."""
    width = terms.shape[-1]
    stop = width - width % 4
    if stop:
        lanes = terms[..., :4].copy()
        for offset in range(4, stop, 4):
            lanes += terms[..., offset:offset + 4]
        total = (lanes[..., 0] + lanes[..., 2]) + (lanes[..., 1] + lanes[..., 3])
    else:
        total = terms[..., 0].copy()
        stop = 1
    for offset in range(stop, width):
        total += terms[..., offset]
    return total


def solve(m: Model, qLD: np.ndarray, qLDiagInv: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve M x = b for b shaped (nenv, ..., nv), without changing inputs."""
    if b.ndim < 2 or b.shape[-1] != m.nv:
        raise ValueError("solve: b must have shape (nenv, ..., nv)")
    if qLD.shape != (b.shape[0], m.nC) or qLDiagInv.shape != (b.shape[0], m.nv):
        raise ValueError("solve: qLD and qLDiagInv must have shape (nenv, nC) and (nenv, nv)")
    if b.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("solve: inputs must be float32 or float64")
    if qLD.dtype != b.dtype or qLDiagInv.dtype != b.dtype:
        raise TypeError("solve: all inputs must have the same dtype")
    x = b.copy()
    broadcast = (b.shape[0],) + (1,) * (b.ndim - 2)
    factors = qLD.reshape((*broadcast, m.nC))
    for row in reversed(range(m.nv)):
        start = m.M_rowadr[row]
        span = slice(start, start + m.M_rownnz[row] - 1)
        ancestors = m.M_colind[span]
        x[..., ancestors] -= factors[..., span] * x[..., row:row + 1]
    x *= qLDiagInv.reshape((*broadcast, m.nv))
    for row, (start, count) in enumerate(zip(m.M_rowadr, m.M_rownnz, strict=True)):
        if count > 1:
            span = slice(start, start + count - 1)
            x[..., row] -= _dot_row(factors[..., span] * x[..., m.M_colind[span]])
    return x


def run(m: Model, d: Data) -> Data:
    """Compute smooth acceleration from the already factored inertia matrix."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("solve_m: enableflags SLEEP (awake-DoF filtering)")
    return d.replace(qacc_smooth=solve(m, d.qLD, d.qLDiagInv, d.qfrc_smooth))
