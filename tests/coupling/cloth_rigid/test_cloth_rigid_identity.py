"""A cloth tied to a rigid body keeps each row's environment identity through a clone, a partial restore and a
fork.

The cloth-rigid link carries the cloth ``env_id`` as ``cloth_env_id``. The coupling solver lists it in
``IDENTITY``, so a copy that moves a row onto another keeps the destination row's own value; two rows with one
identity would be refused by the next cloth-rigid step.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.io.checkpoint.checkpoint_step_extension import identity_fields
from neuron_sim.runtime import attach

DECLARED = 'cloth_env_id'


def _middle(points):
    return np.abs(points[:, 0]) < 0.01


def _sim():
    scene = ns.Scene(dt=1e-3)
    scene.add_box((0.1, 0.1, 0.1), name='crate', pos=(0.0, 0.0, 0.8), mass=1.0)
    scene.add_deformable('cloth', nd.Sheet((0.2, 0.2)), name='sheet',
                         material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6), pos=(0.0, 0.0, 1.0),
                         resolution=0.05, weight=False, attach=[(_middle, 'crate')])
    scene.build(nenv=4, device='cpu')
    return scene.sim


@pytest.fixture
def sim():
    return _sim()


def _identity(sim):
    name = attach.field(sim, 'coupling', DECLARED)
    return name, sim.read(name)[name].copy()


def test_link_names_its_identity(sim):
    assert sim.solver('coupling').IDENTITY == (DECLARED,)
    assert attach.field(sim, 'coupling', DECLARED) in identity_fields(sim)


def test_clone_keeps_each_row_identity(sim):
    name, before = _identity(sim)
    sim.clone([0], [1])
    np.testing.assert_array_equal(sim.read(name)[name], before)
    sim.step()


def test_partial_restore_keeps_each_row_identity(sim, tmp_path):
    name, before = _identity(sim)
    path = tmp_path / 'state.bin'
    sim.save(path)
    sim.step()
    sim.restore(path, labels=[1, 0, 2, 3], selected=np.array([True, False, False, False]))
    np.testing.assert_array_equal(sim.read(name)[name], before)
    sim.step()


def test_fork_keeps_the_template_identities(sim, tmp_path):
    name, before = _identity(sim)
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    np.testing.assert_array_equal(branch.read(name)[name], before)
    branch.step()
