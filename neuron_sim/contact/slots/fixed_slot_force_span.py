# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed-slot spans.
"""Recover contact force row spans without compacting the slots."""

import numpy as np

from neuron_sim.types import ConeType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fixed_slot_force_span",
    summary="Recover each fixed contact slot's constraint force row span without compacting the slots.",
    reference=("fixed_slot_force_span",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def fixed_slot_force_span(contact_dim, efc_address, valid, cone):
    """Return [env, slot, (start, stop)] with exclusive stops; no rows is (-1, -1)."""
    spans = np.full((*efc_address.shape, 2), -1, dtype=efc_address.dtype)
    live = valid & (efc_address >= 0)
    start = efc_address[live]
    dim = contact_dim[live]
    width = np.where(dim > 1, 2 * (dim - 1), dim) if cone == ConeType.PYRAMIDAL else dim
    spans[live, 0] = start
    spans[live, 1] = start + width
    return spans
