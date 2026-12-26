# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched CG loop predicate.
"""Decide whether an environment has another CG round, without updating solver state."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_continue",
    summary="Decide per environment whether the CG solver runs another round.",
    reference=("cg_continue",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def cg_continue(m, d, delta_cost, grad, completed, mode):
    """Use the signed cost change and the raw post-step gradient (nenv, nv).

    completed counts rounds already taken (scalar or per environment). Before
    the first search, pass None, after the caller's initial certificate check.
    Training schedules a fixed budget, including slots that make no progress.
    """
    remaining = np.broadcast_to(np.asarray(completed) < m.opt.iterations, (d.nenv,))
    if mode not in ('training', 'validation'):
        raise ValueError(f'unknown CG mode: {mode}')
    if mode == 'training' or delta_cost is None:
        return remaining

    diagonal = m.M_rowadr + m.M_rownnz - 1
    scale = np.reciprocal(np.maximum(d.M[:, diagonal].sum(axis=1), 1e-15))
    improvement = -delta_cost * scale
    gradient = np.linalg.norm(grad, axis=1) * scale
    tolerance = np.asarray(m.opt.tolerance, dtype=grad.dtype)
    small_gain = (improvement > 0) & (improvement < tolerance)
    return remaining & (delta_cost < 0) & ~small_gain & ~(gradient < tolerance)
