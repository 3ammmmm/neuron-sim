# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: fixed-slot elliptic row parameters.
"""Finish preassembled rows using this frame's elliptic contact slots."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble.reference import finish
from neuron_sim.types import ConstraintType


def elliptic_slot_finish(m, d):
    """Active elliptic rows carry the owning absolute slot in efc_id."""
    env, row = np.nonzero(d.efc_active & (d.efc_type == ConstraintType.CONTACT_ELLIPTIC))
    slot = d.efc_id[env, row]
    normal = row == make_constraint_layout(m).contact_efc_address[slot]
    override = d.contact_solreffriction[env, slot]
    use_override = ~normal & np.any(override, axis=-1)
    solref = d.efc_solref.copy()
    solimp = d.efc_solimp.copy()
    solref[env, row] = np.where(use_override[:, None], override, d.contact_solref[env, slot])
    solimp[env, row] = d.contact_solimp[env, slot]
    return finish(m, d.replace(efc_solref=solref, efc_solimp=solimp))
