# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate per-environment selection.
"""Restart selection for one primal CG iteration."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_restart_select",
    summary="Choose steepest descent or the ordinary CG direction per environment.",
    reference=("cg_restart_select",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def cg_restart_select(restart, Mgrad, ordinary_search):
    """Select rows of -Mgrad or ordinary_search (nenv, nv) using restart (nenv,)."""
    return np.where(restart[:, None], -Mgrad, ordinary_search)
