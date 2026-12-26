"""Porous screen load switched on with Options(terms=...): the row against the operator, then one step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring.case import panel
from tests.cloth.wiring.test_cloth_bend_damping import applied, check_step, per_row

SCREEN = dict(pressure_minus=2., pressure_plus=1., flow_minus=(0., 0., .5), flow_plus=(0., 0., .25),
              porosity=.25, impedance=4.)


def test_cloth_permeability_term():
    model, snapshot = panel()
    before, force = applied(model, snapshot, 'cloth_permeability', **SCREEN)

    def expected(row, nodes):
        return ops.reference('cloth_permeability')(
            before['position'][nodes], before['velocity'][nodes], before['faces'][row], SCREEN['pressure_minus'],
            SCREEN['pressure_plus'], SCREEN['flow_minus'], SCREEN['flow_plus'], SCREEN['porosity'],
            SCREEN['impedance'], fixed=before['fixed'][nodes]).node_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    check_step(model, snapshot, 'cloth_permeability', target, **SCREEN)
