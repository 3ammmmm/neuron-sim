"""Cached CRB indices shared by the reference and future kernel builds."""

import numpy as np

from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import Binding

BINDING = Binding(segment="crb", reads=("cinert", "cdof", "ten_J"), writes=("crb", "M"))


def indices(m):
    """Return CSR rows/columns/diagonal, simple DoFs and armed tendons."""
    def build():
        rows, cols, diag, _ = mass_indices(m)
        simple = np.flatnonzero(m.dof_simplenum).astype(np.int32)
        tendons = np.flatnonzero(m.tendon_armature).astype(np.int32)
        simple.flags.writeable = False
        tendons.flags.writeable = False
        return rows, cols, diag, simple, tendons

    return m.cache(("crb", "indices"), build)
