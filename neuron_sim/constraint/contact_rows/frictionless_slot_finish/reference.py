# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: fixed rows and explicit environment axis.
"""Connect preassembled frictionless rows to this frame's contact parameters."""

import numpy as np

from neuron_sim.constraint.core.constraint_assemble.reference import finish
from neuron_sim.types import ConstraintType


def frictionless_slot_finish(m, d):
    """For active normal rows, efc_id is the owning fixed slot, not the C record id."""
    env, row = np.nonzero(d.efc_active & (d.efc_type == ConstraintType.CONTACT_FRICTIONLESS))
    slot = d.efc_id[env, row]
    solref = d.efc_solref.copy()
    solimp = d.efc_solimp.copy()
    solref[env, row] = d.contact_solref[env, slot]
    solimp[env, row] = d.contact_solimp[env, slot]
    return finish(m, d.replace(efc_solref=solref, efc_solimp=solimp))
