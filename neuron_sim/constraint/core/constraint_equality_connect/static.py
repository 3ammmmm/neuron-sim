# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: cache model-only row and anchor indices.
"""Model constants shared by connect equality implementations."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding, ObjType

STAGES = ("mj_kinematics", "mj_comPos")
BINDING = Binding(
    "constraint_equality_connect", ("xpos", "xmat", "site_xpos", "cdof", "subtree_com", "eq_active"),
    ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active", "efc_pos_imp", "efc_invweight",
     "efc_solref", "efc_solimp"),
)


def _build(m):
    layout = make_constraint_layout(m)
    for family in layout.families:
        if family.name != "equality_connect":
            continue
        rows = np.arange(family.rows.start, family.rows.stop).reshape(-1, 3)
        ids = layout.efc_id[rows[:, 0]]
        kinds = m.eq_objtype[ids]
        if not np.all(np.isin(kinds, (ObjType.BODY, ObjType.SITE))):
            raise NotImplementedError(f"connect object types: {np.unique(kinds)}")
        sites = np.flatnonzero(kinds == ObjType.SITE)
        ends = []
        for objects, anchors in ((m.eq_obj1id, m.eq_data[:, :3]), (m.eq_obj2id, m.eq_data[:, 3:6])):
            bodies = objects[ids].copy()
            site_ids = bodies[sites]
            bodies[sites] = m.site_bodyid[site_ids]
            ends.append((bodies, anchors[ids], site_ids))
        weight = m.body_invweight0[ends[0][0], 0] + m.body_invweight0[ends[1][0], 0]
        return rows, ids, sites, ends, weight, m.eq_solref[ids], m.eq_solimp[ids]
    return None


def connect_table(m):
    return m.cache((BINDING.segment, "anchors"), lambda: _build(m))
