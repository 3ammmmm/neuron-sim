"""The reel buffer selected in place of the drum update of the winch: the drum lengths, span tensions and buffer
displacements of the step match the operator on the step's prediction, and the nodes its projection onto the
effective lengths."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_dual_reel import reeled, weights
from tests.cable.wiring.test_cable_plastic_stretch import chains

BUFFER = dict(mass=0.5, stiffness=2.0, damping=0.25, lower=-0.125, upper=0.25)


@pytest.mark.simulator
def test_reel_buffer_span():
    fields = ('cable_reel_displacement', 'cable_reel_speed')
    state, target, controls, _, solver = reeled(COUNT, fields, reel='buffer', parameters={'cable_reel_buffer': BUFFER})
    got = solver.read()
    after = solver.read(*fields)
    buffer = ops.reference('cable_reel_buffer')
    limit = ops.reference('cable_tension_limit')
    for index, nodes, edges in chains(state):
        slots = nodes[:-1]
        inverse = weights(state, controls, index)
        predicted = got['predicted_position'][index]
        span = np.linalg.norm(predicted[nodes[1:]] - predicted[nodes[:-1]], axis=-1).astype(np.float32)
        want = buffer(span[None], inverse[nodes[:-1]] + inverse[nodes[1:]], target['length'][index][slots],
                      controls['speed'], controls['min_length'], controls['max_length'], 0, 0, BUFFER['mass'],
                      BUFFER['stiffness'], BUFFER['damping'], BUFFER['lower'], BUFFER['upper'], cases.DT)
        projected = limit(state.position[index][None], state.velocity[index][None], inverse, edges,
                          want.effective_length, got['node_force'][index][None], cases.DT, cases.ROUNDS)
        free = nodes[~state.fixed[index][nodes]]
        close(got['length'][index][slots], want.length[0])
        close(got['tension'][index][slots], want.tension[0])
        close(after['cable_reel_displacement'][index][slots], want.displacement[0])
        close(after['cable_reel_speed'][index][slots], want.buffer_speed[0])
        close(got['position'][index][free], projected.position[0][free])
