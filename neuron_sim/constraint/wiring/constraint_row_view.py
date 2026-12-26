"""Binds the simulation's fixed-slot constraint rows to the source-wise row view."""

import numpy as np

from neuron_sim import ops
from neuron_sim.constraint.wiring._rows import row_keys


def run(sim, efc_force, efc_J, efc_active, sources, capacity, device='reference'):
    """Rows, forces and generalized force of the chosen constraint sources in the current state.

    ``sources`` are ``(type, id)`` pairs, ``(query, 2)`` shared by every environment or
    ``(nenv, query, 2)``; ``capacity`` is the number of rows kept per source. Every slot of the
    fixed row layout is scanned and ``efc_active`` excludes the empty ones. The ``(type, id)`` key of each
    slot comes from the model's fixed row layout, so a contact source is found under its contact type and
    slot. Returns the ``ConstraintRowView`` of ``constraint_row_view`` on the simulation's device.
    """
    nefc = np.full(len(efc_J), efc_J.shape[1], np.int32)
    efc_type, efc_id = row_keys(sim._model, efc_J.shape[:2])
    return ops.run('constraint_row_view', efc_type, efc_id, nefc, efc_force, efc_J, sources, capacity,
                   efc_active=efc_active, device=device)
