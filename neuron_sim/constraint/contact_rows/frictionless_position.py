# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: copy only the two row fields.
"""Position fields for one supplied active frictionless contact per environment."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="frictionless_position",
    summary="Position fields for one supplied active frictionless contact per environment.",
    reference=("frictionless_position",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def frictionless_position(contact_dist: np.ndarray, contact_includemargin: np.ndarray):
    """Return (efc_pos, efc_margin) without forming the impedance residual."""
    return contact_dist.copy(), contact_includemargin.copy()
