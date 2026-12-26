# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups.
"""Recover contact-frame forces and torques from assembled solver rows."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import ConeType, Data, Model

OPERATOR = Operator(
    name="contact_force",
    summary="Recover contact-frame forces and torques of every contact slot from the assembled solver rows.",
    reference=("contact_force",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def contact_force(m: Model, d: Data) -> np.ndarray:
    """Return (environment, slot, 6), with zeros for slots without active rows."""
    dims = make_contact_layout(m).contact_dim
    address = make_constraint_layout(m).contact_efc_address
    result = np.zeros((d.nenv, dims.size, 6), dtype=d.efc_force.dtype)
    for dim in np.unique(dims):
        slots = np.flatnonzero((dims == dim) & (address >= 0))
        env, local = np.nonzero((d.contact_cand[:, slots] >= 0) & d.efc_active[:, address[slots]])
        slot = slots[local]
        pyramid = dim > 1 and m.opt.cone == ConeType.PYRAMIDAL
        width = 2 * (dim - 1) if pyramid else dim
        rows = address[slot, None] + np.arange(width)
        force = d.efc_force[env[:, None], rows]
        if pyramid:
            result[env, slot, 0] = force.sum(axis=-1)
            result[env, slot, 1:dim] = (force[:, ::2] - force[:, 1::2]) * d.contact_friction[env, slot, :dim - 1]
        else:
            result[env, slot, :dim] = force
    return result
