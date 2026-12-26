"""Fixed tendon-limit row addresses and per-side model constants."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding

STAGES = ("mj_kinematics", "mj_comPos", "mj_tendon")

BINDING = Binding(segment="constraint_limit_tendon", reads=("ten_length", "ten_J"),
                  writes=("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active",
                          "efc_pos_imp", "efc_invweight", "efc_solref", "efc_solimp"))


def row_table(m):
    def build():
        layout = make_constraint_layout(m)
        for family in layout.families:
            if family.name == "limit_tendon":
                ids = layout.efc_id[family.rows]
                side = np.arange(len(ids)) % 2
                sign = (1 - 2 * side).astype(m.dtype)
                sparse = m.opt.jacobian == 1 or (m.opt.jacobian == 2 and m.nv >= 60)
                has_columns = m.ten_J_rownnz[ids] > 0 if sparse else None
                bound = m.tendon_range[ids, side]
                sign.flags.writeable = bound.flags.writeable = False
                if sparse:
                    has_columns.flags.writeable = False
                return family.rows, ids, sign, bound, has_columns
        return None

    return m.cache(BINDING.segment, build)
