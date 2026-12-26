"""Body and traction loads switched on with Options(terms=...): the row against the operator, then one step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring.case import panel
from tests.cloth.wiring.test_cloth_bend_damping import applied, check_step, per_row

LOAD = dict(density=.5, acceleration=(0., 0., -9.81), traction=(0., .25, 0.))


def test_cloth_mass_load_term():
    model, snapshot = panel()
    before, force = applied(model, snapshot, 'cloth_mass_load', **LOAD)

    def expected(row, nodes):
        result = ops.reference('cloth_mass_load')(
            model.reference[before['node_id'][row, :nodes[1].stop, 0]], before['position'][nodes],
            before['faces'][row], LOAD['density'], before['fixed'][nodes], LOAD['acceleration'], LOAD['traction'])
        return result.body_force + result.face_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    assert_array_equal(before['mass'], snapshot.mass)
    check_step(model, snapshot, 'cloth_mass_load', target, **LOAD)
