"""Reel substeps selected in place of the winch of the cable advance: the drum lengths, tensions, works and
projected nodes of the step match the operator on the restored state."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_dual_reel import reeled, weights
from tests.cable.wiring.test_cable_plastic_stretch import chains

SUBSTEPS = dict(substeps=3, knots=(0.25, 1.0), knot_times=(0.5, 1.0))


@pytest.mark.simulator
def test_reel_substeps_command():
    state, target, controls, _, solver = reeled(COUNT, (), reel='substeps',
                                                parameters={'cable_reel_substeps': SUBSTEPS})
    got = solver.read()
    reel = ops.reference('cable_reel_substeps')
    for index, nodes, edges in chains(state):
        slots = nodes[:-1]
        length = target['length'][index][slots]
        command = length[:, None] + np.float32(controls['speed'] * cases.DT) * np.array(SUBSTEPS['knots'], np.float32)
        want = reel(state.position[index][None], state.velocity[index][None], weights(state, controls, index), edges,
                    length, command, controls['min_length'], controls['max_length'], got['node_force'][index][None],
                    cases.DT, SUBSTEPS['substeps'], cases.ROUNDS, knot_times=SUBSTEPS['knot_times'])
        free = nodes[~state.fixed[index][nodes]]
        close(got['length'][index][slots], want.length[0])
        close(got['tension'][index][slots], want.tension[0])
        close(got['work'][index][slots], want.work[0])
        close(got['position'][index][free], want.position[0][free])
