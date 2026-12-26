"""History-only transaction using indexed_reset_step.selected, not a physics step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.mpm_pbd_attachment.static import History as ParticleHistory
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History as PbdHistory
from neuron_sim.types import Binding

STAGES = ()
EMPTY = ()


class CableHistory(NamedTuple):
    """Cable-rigid exchange ledger plus its persistent owners, not cable/node/body slot numbers.

    committed is (E,), history_impulse (E,C,3), all other fields (E,C).
    On input current.history_id lists resolved active connection IDs (-1 absent).
    target_node=-1 identifies a material point by coordinate instead of node ID.
    """

    committed: np.ndarray
    history_id: np.ndarray
    history_impulse: np.ndarray
    target_cable: np.ndarray
    rigid_id: np.ndarray
    target_node: np.ndarray
    coordinate: np.ndarray


class Result(NamedTuple):
    history: CableHistory | PbdHistory | ParticleHistory | tuple
    claimed_slot: np.ndarray | tuple


BINDING = Binding('coupling_history_reset', ('selected', 'previous', 'current'), Result._fields)
