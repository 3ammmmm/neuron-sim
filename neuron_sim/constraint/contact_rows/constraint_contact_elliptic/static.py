"""Static candidate and row groups for rigid elliptic contacts."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding, ConstraintType

BINDING = Binding(
    segment="constraint_contact_elliptic",
    reads=("contact_dist", "contact_pos", "contact_frame", "contact_includemargin", "contact_geom", "contact_cand",
           "contact_friction", "contact_solref", "contact_solreffriction", "contact_solimp", "cdof", "subtree_com"),
    writes=("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active", "efc_pos_imp", "efc_invweight",
            "efc_solref", "efc_solimp"),
)
STAGES = ("mj_kinematics", "mj_comPos", "mj_collision")


@dataclass(frozen=True)
class Group:
    dim: int
    slots: slice
    rows: slice
    candidates: np.ndarray
    first_geom: np.ndarray
    bodies: np.ndarray
    weight: np.ndarray
    movable: np.ndarray
    normal: np.ndarray


def _build(model):
    rows = make_constraint_layout(model)
    if not np.any(rows.efc_type == ConstraintType.CONTACT_ELLIPTIC):
        return ()
    contact = make_contact_layout(model)
    pair = np.empty(contact.ncand, np.int32)
    for entries in contact.candidates.values():
        for pair_id, start, width in entries:
            pair[start:start + width] = pair_id
    result = []
    for dim in np.unique(contact.contact_dim[contact.contact_dim > 1]):
        if dim not in (3, 4, 6):
            raise NotImplementedError(f"elliptic contact condim={dim}")
        slots = np.flatnonzero(contact.contact_dim == dim)
        candidates = np.flatnonzero(contact.pair_dim[pair] == dim)
        geom = contact.pair_geom[pair[candidates]]
        bodies = model.geom_bodyid[geom]
        weight = model.body_invweight0[bodies, 0].sum(axis=1)
        weld = np.where(model.body_treeid[bodies] >= 0, model.body_weldid[bodies], 0)
        movable = weld[:, 0] != weld[:, 1]
        normal = np.arange(dim) == 0
        for array in (candidates, geom, bodies, weight, movable, normal):
            array.flags.writeable = False
        start = rows.contact_efc_address[slots[0]]
        result.append(Group(dim, slice(slots[0], slots[-1] + 1), slice(start, start + slots.size * dim), candidates,
                            geom[:, 0], bodies, weight, movable, normal))
    return tuple(result)


def groups(model):
    return model.cache((BINDING.segment, "groups"), lambda: _build(model))


def candidate_table(group):
    return np.column_stack((group.candidates, group.first_geom, group.movable, group.weight)).astype(np.float32)
