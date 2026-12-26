# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: cached model indices.
"""Static row selection and constants for tendon equalities."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding

STAGES = ("mj_kinematics", "mj_comPos", "mj_tendon")
_ROWS = ("efc_J", "efc_pos", "efc_pos_imp", "efc_active", "efc_margin", "efc_frictionloss",
         "efc_invweight", "efc_solref", "efc_solimp")
BINDING = Binding("constraint_equality_tendon", ("ten_length", "ten_J", "eq_active", *_ROWS), _ROWS)


def tables(m):
    def build():
        layout = make_constraint_layout(m)
        for family in layout.families:
            if family.name != "equality_tendon":
                continue
            ids = layout.efc_id[family.rows]
            first, second = m.eq_obj1id[ids], m.eq_obj2id[ids]
            paired = second >= 0
            second = np.where(paired, second, first)
            invweight = m.tendon_invweight0[first] + paired * m.tendon_invweight0[second]
            sparse = m.opt.jacobian == 1 or (m.opt.jacobian == 2 and m.nv >= 60)
            nonempty = (m.ten_J_rownnz[first] + m.ten_J_rownnz[second] > 0) if sparse else None
            return family.rows, ids, first, second, paired, invweight, nonempty
        return None

    return m.cache((BINDING.segment, "tables"), build)
