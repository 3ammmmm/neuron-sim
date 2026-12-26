"""Junction exchange switched on as a cable term: node and junction temperatures after a step match the
operator on the ends of the committed snapshot."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_heat import heated, temperatures

BRANCHES = np.array([[0, 0, 0], [0, 1, 1]], np.int32)
JUNCTIONS = dict(branches=BRANCHES, node_capacity=2, junction_capacity=5, resistance=4)


def ends(ids):
    """The (node, junction) pairs and connected masks of ``BRANCHES`` over the flat node slots of ``ids``."""
    nenv, _, capacity = ids.shape
    pairs = np.zeros((nenv, len(BRANCHES), 2), np.int32)
    pairs[..., 1] = BRANCHES[:, 2]
    connected = np.zeros((nenv, len(BRANCHES)), bool)
    for env in range(nenv):
        for index, (cable, end, _) in enumerate(BRANCHES):
            live = np.flatnonzero(ids[env, cable] >= 0)
            if live.size:
                pairs[env, index, 0] = cable * capacity + live[-1 if end else 0]
                connected[env, index] = True
    return pairs, connected


@pytest.mark.simulator
def test_thermal_junction_term():
    initial = temperatures()
    junctions = np.tile(np.array([[280, 330]], np.float32), (COUNT, 1))
    sim, _, _ = heated(ops.Use('cable_thermal_junction', **JUNCTIONS),
                       state={'cable_node_temperature': initial, 'cable_junction_temperature': junctions})
    sim.step()
    solver = sim.solver('cable')
    snapshot = solver.read()
    pairs, connected = ends(snapshot['node_id'])
    assert connected.any()
    want = ops.reference('cable_thermal_junction')(
        initial.reshape(COUNT, -1), junctions, pairs, JUNCTIONS['node_capacity'], JUNCTIONS['junction_capacity'],
        JUNCTIONS['resistance'], cases.DT, connected)
    got = solver.read('cable_node_temperature', 'cable_junction_temperature')
    close(got['cable_node_temperature'], want.temperature.reshape(initial.shape))
    close(got['cable_junction_temperature'], want.junction_temperature)
