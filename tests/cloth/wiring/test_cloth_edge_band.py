"""Boundary band switched on with Options(terms=...): the row against the operator, then one step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring.case import panel
from tests.cloth.wiring.test_cloth_bend_damping import applied, check_step, per_row

BAND = dict(stiffness=4., damping=.25, pretension=.125)


def test_cloth_edge_band_term():
    model, snapshot = panel()
    before, force = applied(model, snapshot, 'cloth_edge_band', **BAND)

    def expected(row, nodes):
        reference = model.reference[before['node_id'][row, :nodes[1].stop, 0]]
        return ops.reference('cloth_edge_band')(
            reference, before['position'][nodes], before['velocity'][nodes], before['faces'][row],
            BAND['stiffness'], damping=BAND['damping'], pretension=BAND['pretension'],
            fixed=before['fixed'][nodes]).node_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    check_step(model, snapshot, 'cloth_edge_band', target, **BAND)
