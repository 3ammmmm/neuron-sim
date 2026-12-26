# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched projection.
"""Frictionless contact projection for an already identified contact."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="frictionless_normal_row",
    summary="Frictionless contact projection for an already identified contact.",
    reference=("frictionless_normal_row",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def frictionless_normal_row(jacp1, jacp2, normal):
    """Project C-ordered point Jacobians (..., nv, 3) onto the normal (..., 3)."""
    return np.einsum('...vc,...c->...v', jacp2 - jacp1, normal)
