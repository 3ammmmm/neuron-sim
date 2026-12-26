"""Model-cached compensated body indices, shared with kernel builds."""

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding(
    segment="passive_gravcomp",
    reads=("xipos", "cdof", "subtree_com"),
    writes=("qfrc_gravcomp",),
)


def body_ids(m):
    """Return read-only int32 indices of non-world bodies with compensation."""
    def build():
        result = (np.flatnonzero(m.body_gravcomp[1:]) + 1).astype(np.int32)
        result.flags.writeable = False
        return result

    return m.cache(("passive_gravcomp", "body_ids"), build)
