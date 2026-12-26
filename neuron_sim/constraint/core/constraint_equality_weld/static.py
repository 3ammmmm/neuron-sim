# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: explicit environment axis.
"""Fixed rows and endpoints for body and site welds."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding, EnableBit, ObjType

STAGES = ("mj_kinematics", "mj_comPos")
OUTPUTS = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active", "efc_pos_imp",
           "efc_invweight", "efc_solref", "efc_solimp")
BINDING = Binding(segment="constraint_equality_weld",
                  reads=("xpos", "xmat", "xquat", "site_xpos", "cdof", "subtree_com", "eq_active", *OUTPUTS),
                  writes=OUTPUTS)


def groups(m):
    def build():
        layout = make_constraint_layout(m)
        result = []
        for family in layout.families:
            if family.name != "equality_weld":
                continue
            if m.opt.enableflags & EnableBit.SLEEP:
                raise NotImplementedError("constraint_equality_weld: SLEEP filtering")
            rows = np.arange(family.rows.start, family.rows.stop).reshape(-1, 6)
            ids = layout.efc_id[rows[:, 0]]
            for kind in np.unique(m.eq_objtype[ids]):
                select = m.eq_objtype[ids] == kind
                eq = ids[select]
                obj1, obj2 = m.eq_obj1id[eq], m.eq_obj2id[eq]
                if kind == ObjType.SITE:
                    body1, body2 = m.site_bodyid[obj1], m.site_bodyid[obj2]
                elif kind == ObjType.BODY:
                    body1, body2 = obj1, obj2
                else:
                    raise NotImplementedError(f"constraint_equality_weld: eq_objtype {kind}")
                weight = np.repeat(m.body_invweight0[body1] + m.body_invweight0[body2], 3, axis=1)
                arrays = (rows[select], eq, obj1, obj2, body1, body2, weight)
                for array in arrays:
                    array.flags.writeable = False
                result.append((kind, *arrays))
        return tuple(result)

    return m.cache((BINDING.segment, "groups"), build)
