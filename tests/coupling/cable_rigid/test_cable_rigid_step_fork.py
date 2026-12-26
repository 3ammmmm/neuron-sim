"""Sim.fork and ns.load of a scene with a cable tied to a rigid body: the branch's coupling handle reads and
writes the branch's cable grid, never the template's."""

from copy import copy

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step


def _scene(device):
    scene = ns.Scene(dt=1e-3)
    scene.add_sphere(0.05, name='weight', pos=(0.5, 0.0, 1.0), mass=0.5)
    scene.add_deformable('cable', nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name='rope',
                         material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4, linear_density=0.1),
                         resolution=0.1, pin=[0], attach=[([5], 'weight')])
    sim = scene.build(nenv=2, device=device)
    return scene, sim


def test_copy_has_its_own_resident_frames():
    """The copy ``Sim.fork`` makes of the frame owner keeps the Sim under ``_sim`` and copies resident state."""
    frames = type('Frames', (), {})()
    frames.marker = 1
    resident = object.__new__(cable_rigid_step.ResidentFrames)
    resident.frames = frames
    resident.settings = dict(link_rest_length=1, link_stiffness=0, link_damping=0)
    resident.target = {'cable_id': np.zeros((2, 1, 3), np.int64)}
    owner = cable_rigid_step.Cable('template', ('end',))
    owner.resident = resident
    assert owner._sim == owner.sim == 'template'
    branch = copy(owner)
    assert branch._sim == 'template' and branch.endpoints == owner.endpoints
    assert branch.resident is not resident
    assert branch.resident.frames is not frames and branch.resident.frames.marker == 1
    branch.resident.settings['link_stiffness'] = 5
    branch.resident.target['cable_id'][:] = 7
    assert resident.settings['link_stiffness'] == 0
    assert not resident.target['cable_id'].any()


@pytest.mark.simulator
@pytest.mark.parametrize('make', ['fork', 'load'])
def test_branch_coupling_handle_owns_its_cable_grid(tmp_path, make):
    scene, sim = _scene('simulator')
    scene.step(5)
    path = tmp_path / 'state.bin'
    sim.save(path)
    saved = sim.solver('coupling').read('position', 'velocity')
    scene.step(5)
    moved = sim.solver('coupling').read('position', 'velocity')
    links = sim.solver('coupling').read('link_stiffness')['link_stiffness']
    assert not np.array_equal(moved['position'], saved['position'])

    branch = sim.fork(path) if make == 'fork' else ns.load(path, like=sim)
    handle = branch.solver('coupling')
    assert handle._cable is not sim.solver('coupling')._cable
    assert handle._cable._sim is branch and sim.solver('coupling')._cable._sim is sim
    for name, value in handle.read('position', 'velocity').items():
        np.testing.assert_array_equal(value, saved[name], err_msg=name)

    handle.write(link_stiffness=np.float32(2.0) * links)
    branch.step(3)
    np.testing.assert_array_equal(handle.read('link_stiffness')['link_stiffness'], 2 * links)
    np.testing.assert_array_equal(sim.solver('coupling').read('link_stiffness')['link_stiffness'], links)
    for name, value in sim.solver('coupling').read('position', 'velocity').items():
        np.testing.assert_array_equal(value, moved[name], err_msg=name)
    assert not np.array_equal(handle.read('position')['position'], saved['position'])
