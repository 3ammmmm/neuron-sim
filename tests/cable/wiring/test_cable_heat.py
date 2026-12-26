"""Heat conduction switched on as a cable term: the node temperatures after a step match the operator on the
committed snapshot."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close

HEAT = dict(area=0.0625, conductivity=0.5, heat_capacity=4, transfer=0.25, ambient=290, edge_source=2)


def temperatures(count=COUNT):
    """Initial node temperatures that differ along every cable."""
    target, _ = cases.inputs(count, 0, None)
    grid = target['position'].shape[:-1]
    return np.broadcast_to(300 + 4 * np.arange(grid[-1], dtype=np.float32), grid).copy()


def heated(*terms, state, count=COUNT, length=None, **options):
    """A Sim on the simulator with the first frame of the step entry cases, ``terms`` switched on and the
    added ``state``; also the frame's target and controls. ``length`` maps a segment slot to the length it gets
    in every environment instead of the case's."""
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    sim = Sim(XML, count, 'sim')
    target, controls = cases.inputs(count, 0, None)
    for slot, value in (length or {}).items():
        target['length'][..., slot] = value
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, terms=terms, state=state, **options))
    return sim, target, controls


def advanced(snapshot, temperature, call):
    """``temperature`` with the rows of every live chain with an edge replaced by the temperature of
    ``call(group, rows)``."""
    from neuron_sim.cable.solver import chains

    out = np.array(temperature, copy=True)
    for group in chains(snapshot):
        if len(group.edges):
            group.place(out, call(group, group.nodes(temperature)).temperature)
    return out


def temperature_after(sim):
    return sim.solver('cable').read('cable_node_temperature')['cable_node_temperature']


@pytest.mark.simulator
def test_heat_term():
    initial = temperatures()
    sim, _, _ = heated(ops.Use('cable_heat', **HEAT), state={'cable_node_temperature': initial})
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_heat')
    want = advanced(snapshot, initial, lambda group, nodes: reference(
        group.nodes(snapshot['position']), group.edges, nodes, HEAT['area'], HEAT['conductivity'],
        HEAT['heat_capacity'], cases.DT, transfer=HEAT['transfer'], ambient=HEAT['ambient'],
        edge_source=HEAT['edge_source']))
    assert np.any(want != initial)
    close(temperature_after(sim), want)
