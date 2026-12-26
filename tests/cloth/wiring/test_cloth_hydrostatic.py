"""Hydrostatic load switched on with Options(terms=...): the row against the operator, then one step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring.case import panel
from tests.cloth.wiring.test_cloth_bend_damping import applied, check_step, per_row

LIQUID = dict(level_minus=.25, level_plus=0., density_minus=1000., density_plus=0., gravity=(0., 0., -9.81))


def test_cloth_hydrostatic_term():
    model, snapshot = panel()
    before, force = applied(model, snapshot, 'cloth_hydrostatic', **LIQUID)

    def expected(row, nodes):
        return ops.reference('cloth_hydrostatic')(
            before['position'][nodes], before['faces'][row], LIQUID['level_minus'], LIQUID['level_plus'],
            LIQUID['density_minus'], LIQUID['density_plus'], gravity=LIQUID['gravity'],
            fixed=before['fixed'][nodes]).node_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    check_step(model, snapshot, 'cloth_hydrostatic', target, **LIQUID)
