# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalSearch mass cost.
"""Relative mass cost along a primal search direction."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_mass_delta",
    summary="Relative mass cost along a primal search direction.",
    reference=("search_mass_delta",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def search_mass_delta(mass, offset, search, alpha):
    """Evaluate one step per environment; offset is qacc - qacc_smooth, mass is (nenv, nv, nv)."""
    mass_search = np.einsum('eij,ej->ei', mass, search)
    linear = (offset * mass_search).sum(axis=1)
    quadratic = 0.5 * (search * mass_search).sum(axis=1)
    return alpha * (linear + alpha * quadratic)
