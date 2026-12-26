# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalSearch mass derivatives.
"""Directional derivatives of the primal line search's mass cost."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_mass_derivatives",
    summary="Directional derivatives of the primal line search's mass cost.",
    reference=("search_mass_derivatives",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def search_mass_derivatives(mass, offset, search, alpha):
    """Return slope and curvature at one step per environment; offset is qacc - qacc_smooth."""
    mass_search = np.einsum('eij,ej->ei', mass, search)
    initial_slope = (offset * mass_search).sum(axis=1)
    curvature = (search * mass_search).sum(axis=1)
    return initial_slope + alpha * curvature, curvature
