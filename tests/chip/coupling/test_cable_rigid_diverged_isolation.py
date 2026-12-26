"""On trainium a cable tied to a rigid body that diverges in one environment may put non-finite loads on that
environment's body. The rigid step must keep them inside that environment: the other environment steps exactly as in
a clean run. The body rests on a plane, so the step runs the plane-sphere contact kernel, whose transpose moves rows
across partitions."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.runtime import attach

pytestmark = pytest.mark.chip

BAD = 1
GOOD = 0


def _scene():
    scene = ns.Scene(dt=1e-3)
    scene.add_plane(pos=(0.0, 0.0, 0.95))              # the weight touches it: plane-sphere contact every step
    scene.add_sphere(0.05, name='weight', pos=(0.5, 0.0, 1.0), mass=0.5)
    scene.add_deformable('cable', nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name='rope',
                         material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4, linear_density=0.1),
                         resolution=0.1, pin=[0], attach=[([5], 'weight')])
    return scene, scene.build(nenv=2, device='trainium')


def _poison(sim):
    """Put a NaN into the committed cable of environment ``BAD``."""
    restored = np.array(sim.read('cable_restored')['cable_restored'], copy=True)
    ids = sim.solver('coupling').read('node_id')['node_id'][BAD]
    cable, slot = np.argwhere(ids >= 0)[0]
    restored[BAD, cable, slot, 1] = np.nan
    attach.write_state(sim, cable_restored=restored)    # the commit is step-written state, not a sim.write input


def test_diverged_cable_rigid_row_stays_in_its_environment():
    scene, sim = _scene()
    clean_scene, clean = _scene()
    scene.step(2)
    clean_scene.step(2)
    _poison(sim)
    assert sim.solver('coupling').diverged()[BAD]

    scene.step(20)
    clean_scene.step(20)
    for name in ('qpos', 'qvel'):
        poisoned, expected = sim.read(name)[name], clean.read(name)[name]
        assert np.isfinite(poisoned[GOOD]).all(), name
        np.testing.assert_allclose(poisoned[GOOD], expected[GOOD], rtol=1e-6, atol=1e-7, err_msg=name)
    assert not sim.solver('coupling').diverged()[GOOD]
