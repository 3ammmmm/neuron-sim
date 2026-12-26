"""Exchange contract for assembled contact groups and solver writeback."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.newton.solve_newton.static import BINDING as SOLVE
from neuron_sim.types import Binding, ConeType, Data

STAGES = ('mj_forward',)
BINDING = Binding('cone_step', (*SOLVE.reads, 'efc_type', 'efc_id', 'contact_dim', 'contact_cand', 'contact_geom'),
                  SOLVE.writes)


@dataclass(frozen=True)
class ConeGroups:
    """Environment × contact slot. Row indices refer to input order; -1 denotes padding."""

    contact_cand: np.ndarray
    contact_geom: np.ndarray
    contact_dim: np.ndarray
    contact_friction: np.ndarray
    rows: np.ndarray
    valid: np.ndarray
    active: np.ndarray


@dataclass(frozen=True)
class ConeStep:
    data: Data
    groups: ConeGroups
    contact_force: np.ndarray


def group_layout(model):
    def build():
        contacts = make_contact_layout(model)
        start = make_constraint_layout(model).contact_efc_address
        dim = contacts.contact_dim
        pyramid = model.opt.cone == ConeType.PYRAMIDAL
        width = np.where((dim > 1) & pyramid, 2 * (dim - 1), dim)
        axis = np.arange(10 if pyramid else 6)
        rows = np.where((start[:, None] >= 0) & (axis < width[:, None]), start[:, None] + axis, -1)
        pair = np.empty(contacts.ncand, dtype=np.int32)
        for entries in contacts.candidates.values():
            for index, first, count in entries:
                pair[first:first + count] = index
        rows.flags.writeable = pair.flags.writeable = False
        return rows, pair

    return model.cache((BINDING.segment, 'layout'), build)
