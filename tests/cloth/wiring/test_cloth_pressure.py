"""Closed-shell pressure switched on with Options(terms=...): the row against the operator, then one step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring.case import shell
from tests.cloth.wiring.test_cloth_bend_damping import applied, check_step, per_row

GAS = dict(reference_volume=1 / 6, coefficient=2., external_pressure=1.)


def test_cloth_pressure_term():
    model, snapshot = shell()
    before, force = applied(model, snapshot, 'cloth_pressure', **GAS)

    def expected(row, nodes):
        return ops.reference('cloth_pressure')(
            before['position'][nodes], before['faces'][row], GAS['reference_volume'], GAS['coefficient'],
            GAS['external_pressure']).node_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    check_step(model, snapshot, 'cloth_pressure', target, **GAS)
