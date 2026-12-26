"""pbd_chamber_valves as a term of the PBD step: two tetrahedral chambers sharing a wall and one valve.

The helpers here build the two-shell PBD scene (five nodes, node 0 fixed, one hard edge; the
second environment disabled) and are imported by the other gas and volume wiring tests.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, NENV, compare, rows, start
from tests.runtime.test_step_extension_behaviour import XML

SHELLS = ns.pbd.Plan((21, 22, 23, 24, 25), ((0, 1),), mode='distance', iterations=1)
CELLS = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
TRIANGLES = CELLS[:, [[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]]].reshape(-1, 3)
LABELS = np.repeat(np.arange(2), 4)
POSITION = rows([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2]])
INV_MASS = rows([0, .1, .1, .1, .1])


def shells(*terms, carried=None, **inputs):
    """A Sim with the two-shell PBD scene and ``terms`` switched on; ``inputs`` replace scene inputs."""
    velocity = np.zeros_like(POSITION)
    velocity[:, 3, 2] = .05
    scene = dict(position=POSITION.copy(), velocity=velocity, acceleration=np.zeros_like(POSITION),
                 inv_mass=INV_MASS, valid=np.ones(INV_MASS.shape, bool),
                 families={'distance': (np.array([80]), rows([2]), rows([0]), rows([True], bool))})
    scene.update(inputs)
    sim = Sim(XML, nenv=NENV, dtype=np.float64)
    sim.attach(ns.pbd.Options(SHELLS, **scene, terms=terms, carried=carried))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def shells_advanced(**inputs):
    """The PBD state of the two-shell scene after one step without terms."""
    sim = shells(**inputs)
    sim.step()
    return sim.solver('pbd').read()


CONSTANTS = dict(external_pressure=rows([1, 1]), triangles=TRIANGLES, face_chamber=LABELS, valves=np.array([[0, 1]]),
                 conductance=rows([.5]), one_way=np.array([False]))
CARRIED = dict(chamber_inventory=rows([1.5, 2]), valve_opening=rows([1]))


def test_chamber_valves_continues_the_step():
    state = shells_advanced()
    sim = shells(ops.Use('pbd_chamber_valves', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_chamber_valves')(**start(state), **CONSTANTS,
                                                 inventory=CARRIED['chamber_inventory'],
                                                 opening=CARRIED['valve_opening'])
    assert np.all(result.flow[ENABLED] != 0)
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'chamber_inventory': result.inventory},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_chamber_valves_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        shells(ops.Use('pbd_chamber_valves', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        shells(ops.Use('pbd_chamber_valves'), carried=CARRIED)
