"""Static gathers for six-component elliptic contacts; padding repeats the normal row."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import ConeType


@dataclass(frozen=True)
class ConeRows:
    slots: np.ndarray
    rows: np.ndarray
    valid: np.ndarray


def cone_rows(m):
    def build():
        address = make_constraint_layout(m).contact_efc_address
        dim = make_contact_layout(m).contact_dim
        slots = np.flatnonzero((m.opt.cone == ConeType.ELLIPTIC) & (address >= 0) & (dim > 1))
        axis = np.arange(6)
        valid = axis < dim[slots, None]
        rows = address[slots, None] + np.where(valid, axis, 0)
        return ConeRows(slots, rows, valid)

    return m.cache(('solver', 'cone_rows'), build)
