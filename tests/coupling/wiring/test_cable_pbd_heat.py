"""cable_pbd_heat on the joined pbd-cable link, against the operator on the state both topics just advanced to.

The helpers give the cable of the step entry cases (first frame) keeping node temperatures (cable_heat) and a
simulator Sim with the cable model; other tests of joined links with the cable import them.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.cable_pbd_heat.reference import Nodes
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import HEAT, temperatures
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, pbd_options

CONSTANTS = dict(edges=np.array([[0, 1], [1, 2], [2, 3], [3, 4]]), faces=np.array([[0, 1, 2], [1, 2, 3]]),
                 intervals=np.broadcast_to(np.array([[.25, 1.5], [1., 2.5]], np.float32), (NENV, 2, 2)).copy(),
                 weights=np.broadcast_to(np.array([.25, .25, .5], np.float32), (NENV, 2, 3)).copy(),
                 resistance=.5, cable_capacity=2., pbd_capacity=3.)


def cable_options(*terms, nenv=NENV):
    """The first frame of the cable step entry cases, keeping node temperatures (cable_heat), and ``terms``."""
    target, controls = cases.inputs(nenv, 0, None)
    return ns.cable.Options(target, cases.MATERIALS, controls, terms=(ops.Use('cable_heat', **HEAT), *terms),
                            state={'cable_node_temperature': temperatures(nenv)})


def cable_sim(*options, nenv=NENV):
    """A simulator Sim on the cable model of the step entry cases with ``options`` attached."""
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    sim = Sim(XML, nenv, 'sim')
    sim.attach(*options)
    return sim


def joined(*terms):
    options = (pbd_options(), cable_options())
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('cable', 'pbd'), terms=terms),)
    return cable_sim(*options)


@pytest.mark.simulator
def test_cable_pbd_heat():
    plain, heated = joined(), joined(ops.Use('cable_pbd_heat', **CONSTANTS))
    plain.step()
    heated.step()
    snapshot = plain.solver('cable').committed()
    grid = plain.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    pbd = plain.solver('pbd').read('valid', 'thermal_temperature')
    position = snapshot['position'].reshape(NENV, -1, 3)
    temperature = grid.reshape(NENV, -1)
    held = snapshot['node_id'].reshape(NENV, -1) < 0
    expected = ops.reference('cable_pbd_heat')(
        position, CONSTANTS['edges'], Nodes(temperature, np.full(temperature.shape, 2, np.float32), held),
        Nodes(pbd['thermal_temperature'], np.full((NENV, 4), 3, np.float32), ~pbd['valid']), CONSTANTS['faces'],
        CONSTANTS['intervals'], CONSTANTS['weights'], CONSTANTS['resistance'], np.float32(cases.DT))
    assert not np.array_equal(expected.pbd.temperature, pbd['thermal_temperature'])
    close(heated.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
          expected.cable.temperature.reshape(grid.shape))
    close(heated.solver('pbd').read('thermal_temperature')['thermal_temperature'], expected.pbd.temperature)


@pytest.mark.simulator
def test_pbd_environment_switched_off_keeps_its_temperatures():
    """PBD ``enabled`` false in environment 1: its PBD nodes are held at their temperature, as fixed ones."""
    heated = joined(ops.Use('cable_pbd_heat', **CONSTANTS))
    enabled = np.ones(NENV, bool)
    enabled[1] = False
    heated.solver('pbd').write(enabled=enabled)
    before = heated.solver('pbd').read('thermal_temperature')['thermal_temperature']
    heated.step()
    after = heated.solver('pbd').read('thermal_temperature')['thermal_temperature']
    np.testing.assert_array_equal(after[1], before[1])


@pytest.mark.simulator
def test_a_nan_pbd_temperature_holds_its_row():
    """A NaN PBD temperature on a valid node of environment 1 neither stops the batch nor exchanges: the cable and
    the PBD temperatures of that row stay as they were, and the other rows exchange as in the run without it."""
    from tests.coupling.wiring.test_cloth_cable_coupling import call

    use = ops.Use('cable_pbd_heat', **CONSTANTS)
    clean, held = joined(use), joined(use)
    solver = held.solver('pbd')
    node = int(np.flatnonzero(solver.read('valid')['valid'][1])[0])
    value = solver.read('thermal_temperature')['thermal_temperature']
    value[1, node] = np.nan
    solver.write(thermal_temperature=value)

    def temperatures_of(sim):
        return (sim.solver('pbd').read('thermal_temperature')['thermal_temperature'],
                sim.solver('cable').read('cable_node_temperature')['cable_node_temperature'])

    before, start = temperatures_of(held), temperatures_of(clean)
    call(clean, use)
    call(held, use)
    for kept, new, want in zip(before, temperatures_of(held), temperatures_of(clean), strict=True):
        np.testing.assert_array_equal(new[1], kept[1])
        close(new[[0, 2]], want[[0, 2]])
    assert not np.array_equal(temperatures_of(clean)[0][1], start[0][1])
