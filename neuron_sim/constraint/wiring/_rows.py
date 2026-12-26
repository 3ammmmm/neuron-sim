"""The fixed row keys of a model as the row queries take them."""

import numpy as np


def row_keys(model, shape):
    """``efc_type`` and ``efc_id`` of the model's fixed row layout, broadcast to ``shape`` ``(nenv, nefc)``.

    The key of each row slot is fixed by the model. The step does not write the keys, and a Sim keeps the
    zero keys of a new batch in its contact slots, so a query that selects rows by owner reads them here.
    """
    from neuron_sim.runtime.layout_constraint import make_constraint_layout

    layout = make_constraint_layout(model)
    return (np.ascontiguousarray(np.broadcast_to(layout.efc_type, shape)),
            np.ascontiguousarray(np.broadcast_to(layout.efc_id, shape)))
