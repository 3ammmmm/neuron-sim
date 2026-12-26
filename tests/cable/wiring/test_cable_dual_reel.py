"""The dual reel selected in place of the winch of the cable advance: lengths, tensions, end changes, projected
nodes and the material interval of the step match the operator on the restored state."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.cable.core.cable_batch_state import reference as batch
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_plastic_stretch import chains

FULL = 3
DUAL = dict(capacity=8.0, travel=0.0625)


def reeled(count, fields, **options):
    """One step of a Sim on the simulator with the first frame of the step entry cases and ``options``: the
    restored state, the target, the controls, the added ``fields`` before the step and the solver."""
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    target, controls = cases.inputs(count, 0, None)
    state = batch.State(**schema.unpack(cases.MODEL, target))
    sim = Sim(XML, count, 'sim')
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, **options))
    solver = sim.solver('cable')
    before = solver.read(*fields) if fields else {}             # read() with no name reads every field
    sim.step()
    return state, target, controls, before, solver


def weights(state, controls, index):
    """Inverse node masses of one chain: zero on fixed nodes."""
    return np.where(state.fixed[index], 0, controls['inv_mass']).astype(np.float32)


@pytest.mark.simulator
def test_dual_reel_payout():
    state, target, controls, before, solver = reeled(
        FULL, ('cable_reel_interval',), reel='dual', parameters={'cable_dual_reel': DUAL})
    got = solver.read()
    interval = solver.read('cable_reel_interval')['cable_reel_interval']
    reel = ops.reference('cable_dual_reel')
    begin = ops.locate('cable_dual_reel', 'static').State
    for index, nodes, _ in chains(state):
        length = target['length'][index]
        position, velocity = state.position[index], state.velocity[index]
        request = np.full(2, controls['speed'] * cases.DT, np.float32)
        want = reel(begin(position[None], velocity[None], before['cable_reel_interval'][index][:1],
                          np.array([length.sum()], np.float32), np.array([state.reverse[index]])),
                    weights(state, controls, index), length, DUAL['capacity'], request, DUAL['travel'],
                    position[[0, -1]], velocity[[0, -1]], got['node_force'][index], cases.DT, cases.ROUNDS)
        free = nodes[~state.fixed[index][nodes]]
        close(got['length'][index], want.reference_length[0])
        close(got['tension'][index], want.tension[0])
        close(got['actual_change'][index][[0, -1]], want.actual_change[0])
        close(got['position'][index][free], want.state.position[0][free])
        close(interval[index], want.interval[0])
