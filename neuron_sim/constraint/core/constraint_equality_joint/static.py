"""Model-cached joint equality addresses and coefficients."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding, EnableBit

STAGES = ()

BINDING = Binding(
    segment="constraint_equality_joint",
    reads=("qpos", "eq_active"),
    writes=("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active",
            "efc_pos_imp", "efc_invweight", "efc_solref", "efc_solimp"),
)


@dataclass(frozen=True)
class JointRows:
    rows: slice
    eq_id: np.ndarray
    local: np.ndarray
    paired: np.ndarray
    qpos1: np.ndarray
    qpos2: np.ndarray
    dof1: np.ndarray
    dof2: np.ndarray
    ref1: np.ndarray
    ref2: np.ndarray
    offset: np.ndarray
    coef: np.ndarray
    invweight: np.ndarray
    solref: np.ndarray
    solimp: np.ndarray


def joint_rows(m):
    def build():
        layout = make_constraint_layout(m)
        rows = next((family.rows for family in layout.families if family.name == "equality_joint"), None)
        if rows is None:
            return None
        if m.opt.enableflags & EnableBit.SLEEP:
            raise NotImplementedError("constraint_equality_joint: SLEEP")
        eq_id = layout.efc_id[rows]
        first, second = m.eq_obj1id[eq_id], m.eq_obj2id[eq_id]
        paired = np.flatnonzero(second >= 0)
        qpos1, qpos2 = m.jnt_qposadr[first], m.jnt_qposadr[second[paired]]
        dof1, dof2 = m.jnt_dofadr[first], m.jnt_dofadr[second[paired]]
        invweight = m.dof_invweight0[dof1]
        invweight[paired] += m.dof_invweight0[dof2]
        return JointRows(rows, eq_id, np.arange(eq_id.size), paired, qpos1, qpos2, dof1, dof2,
                         m.qpos0[qpos1], m.qpos0[qpos2], m.eq_data[eq_id, 0], m.eq_data[eq_id[paired], 1:5].T,
                         invweight, m.eq_solref[eq_id], m.eq_solimp[eq_id])

    return m.cache((BINDING.segment, "rows"), build)
