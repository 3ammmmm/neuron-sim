# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: static layout indices.
"""Shared binding and row indices for friction loss."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding

STAGES = ("mj_kinematics", "mj_comPos", "mj_tendon")
_ROW_FIELDS = (
    "efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active",
    "efc_pos_imp", "efc_invweight", "efc_solref", "efc_solimp",
)
BINDING = Binding("constraint_friction", ("ten_J", *_ROW_FIELDS), _ROW_FIELDS)


def tables(m):
    def build():
        layout = make_constraint_layout(m)
        groups = []
        for family in layout.families:
            if family.name in ("friction_dof", "friction_tendon"):
                rows = family.rows
                indices = np.arange(rows.start, rows.stop, dtype=np.int32)
                indices.flags.writeable = False
                groups.append((family.name, rows, indices, layout.efc_id[rows]))
        return tuple(groups)

    return m.cache(("constraint_friction", "tables"), build)
