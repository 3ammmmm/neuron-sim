"""Plastic stretch selected as the axial law of the cable advance: the history and nodal loads of the step
match the operator on the restored state."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.cable.core.cable_batch_state import reference as batch
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close

PLASTIC = dict(yield_tension=0.01, hardening=0.0625)


def first_frame():
    """The first frame of the step entry cases without bending, its restored state and material response."""
    target, controls = cases.inputs(COUNT, 0, None)
    controls = controls | {'bending_stiffness': 0}
    state = batch.State(**schema.unpack(cases.MODEL, target))
    return target, controls, state, batch.run(cases.MATERIALS, state, cases.DT)


def advanced(target, controls, **options):
    """The cable snapshot after one step of a Sim on the simulator with ``options``."""
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    sim = Sim(XML, COUNT, 'sim')
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, **options))
    sim.step()
    return sim.solver('cable').read()


def chains(state):
    """Index, live nodes and the edges between consecutive live nodes of every chain with an edge."""
    for index in np.ndindex(state.cable_id.shape):
        nodes = np.flatnonzero(state.node_id[index] >= 0)
        if nodes.size > 1:
            yield index, nodes, np.column_stack((nodes[:-1], nodes[1:]))


def loads(controls, response, index):
    """Nodal loads the advance adds to every axial law: the external control and the material response."""
    return controls['external_force'][index] + response.node_force[index]


@pytest.mark.simulator
def test_plastic_stretch_axial_law():
    target, controls, state, response = first_frame()
    got = advanced(target, controls, axial='plastic', parameters={'cable_plastic_stretch': PLASTIC})
    law = ops.reference('cable_plastic_stretch')
    yielded = False
    for index, nodes, edges in chains(state):
        slots = nodes[:-1]
        want = law(state.position[index][None], edges, state.reference_length[index][slots], controls['stiffness'],
                   PLASTIC['yield_tension'], PLASTIC['hardening'], state.plastic_stretch[index][slots])
        yielded |= bool(np.any(want.yielded))
        close(got['plastic_stretch'][index][slots], want.plastic_stretch[0])
        close(got['node_force'][index][nodes], (want.node_force[0] + loads(controls, response, index))[nodes])
    assert yielded
