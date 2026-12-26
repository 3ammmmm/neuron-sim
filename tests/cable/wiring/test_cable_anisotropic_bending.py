"""Anisotropic bending selected as the bending law of the cable advance: the nodal loads of the step match the
operator on the restored state with the hinge frames of the stored material directors."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_plastic_stretch import chains, first_frame, loads

BEND = 0.03125
ANISOTROPIC = dict(ratio=4.0, rest_director=0.0625, rest_binormal=-0.03125)


def bent(**options):
    """One step of a Sim on the simulator whose advance bends only (no axial spring or damping), with
    ``options``; the controls, restored state, material response, stored directors before the step and the
    Sim."""
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    target, controls, state, response = first_frame()
    controls = controls | {'bending_stiffness': BEND, 'stiffness': 0, 'damping': 0}
    sim = Sim(XML, COUNT, 'sim')
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, **options))
    material = sim.solver('cable').read('cable_material')['cable_material']
    sim.step()
    return sim, controls, state, response, material


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def hinge_frames(position, material, nodes):
    """Per slot of one chain: the mean director of the two segments of every interior node without its
    tangent-bisector component, and the bisector cross that axis."""
    frame = np.zeros((len(position), 2, 3), np.float32)
    tangent = unit(np.diff(position[nodes], axis=0))
    bisector = unit(tangent[:-1] + tangent[1:])
    axis = material[nodes[:-2]] + material[nodes[1:-1]]
    axis -= np.sum(axis * bisector, axis=-1, keepdims=True) * bisector
    frame[nodes[1:-1], 0] = axis
    frame[nodes[1:-1], 1] = np.cross(bisector, axis)
    return frame


@pytest.mark.simulator
def test_anisotropic_bending_law():
    sim, controls, state, response, material = bent(
        bending='anisotropic', parameters={'cable_anisotropic_bending': ANISOTROPIC})
    got = sim.solver('cable').read()
    law = ops.reference('cable_anisotropic_bending')
    stiffness = (BEND, ANISOTROPIC['ratio'] * BEND)
    rest = (ANISOTROPIC['rest_director'], ANISOTROPIC['rest_binormal'])
    bending = False
    for index, nodes, edges in chains(state):
        position = state.position[index]
        frame = hinge_frames(position, material[index], nodes)
        want = law(position[None], edges, frame[None], stiffness, rest)
        bending |= bool(np.any(want.node_force[0][nodes] != 0))
        close(got['node_force'][index][nodes], (want.node_force[0] + loads(controls, response, index))[nodes])
    assert bending
