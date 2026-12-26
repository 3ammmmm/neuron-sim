# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis.
"""Gradient-only stopping criterion for CG without islands."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.reference import full_m

OPERATOR = Operator(
    name="cg_gradient_stop",
    summary="Per-environment CG stop bit from the scaled gradient norm.",
    reference=("gradient_stop",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def gradient_stop(m, d, grad):
    """Return one stop bit per environment for raw gradients of shape (nenv, nv)."""
    trace = np.trace(full_m(m, d), axis1=1, axis2=2)
    scale = np.reciprocal(np.maximum(trace, 1e-15))
    return scale * np.linalg.norm(grad, axis=1) < np.asarray(m.opt.tolerance, dtype=grad.dtype)
