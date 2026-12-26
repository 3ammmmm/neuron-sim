"""A cable tied to a rigid body that diverges (NaN) in one environment stops only that environment: the link keeps
the diverged row as it is and puts no load on its body, the other environments step on, a write of a grid read
from the link keeps the row, and Sim.reset recovers it. A body pose that is not finite holds the row the same way."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import step_extension
from tests.coupling.cable_rigid.test_cable_rigid_controls import _attached
from tests.coupling.cable_rigid.test_cable_rigid_step_fork import _scene

BAD = 1


def _poison(sim, env=BAD):
    """Put a NaN into the grid position of the first live node of ``env``."""
    name = step_extension.qualified_names(sim, 'coupling').get('grid_position', 'grid_position')
    position = np.array(getattr(sim._data, name), copy=True)
    ids = sim.solver('coupling').read('node_id')['node_id'][env]
    cable, slot = np.argwhere(ids >= 0)[0]
    position[env, cable, slot, 0] = np.nan
    sim._data = sim._data.replace(**{name: position})


@pytest.mark.simulator
def test_diverged_row_does_not_stop_the_batch():
    scene, sim = _scene('simulator')
    handle = sim.solver('coupling')
    scene.step(2)
    _poison(sim)
    poisoned = handle.read('position')['position']
    equal(handle.diverged(), [False, True])

    scene.step(2)                  # the step goes on; the diverged row is kept as it is
    equal(handle.diverged(), [False, True])
    after = handle.read('position', 'qfrc_coupling')
    equal(after['position'][BAD], poisoned[BAD])
    assert np.isfinite(after['position'][0]).all()
    assert not np.array_equal(after['position'][0], poisoned[0])
    equal(after['qfrc_coupling'][BAD], 0)
    assert np.isfinite(sim.read('qpos')['qpos']).all()

    handle.write(target=handle._cable.read())  # a grid read from the link holds the row as it is
    scene.step(1)
    equal(handle.diverged(), [False, True])

    sim.reset([BAD])
    assert not handle.diverged().any()
    scene.step(2)
    assert np.isfinite(handle.read('position')['position']).all()


@pytest.mark.simulator
def test_write_refuses_a_nan_row_whose_environment_did_not_diverge():
    """A NaN target row in an environment that did not diverge is a user error: the write is refused, naming the
    environment, and the link keeps its grid."""
    scene, sim = _scene('simulator')
    handle = sim.solver('coupling')
    scene.step(2)
    target = handle._cable.read()
    ids = target['node_id'][BAD]
    cable, slot = np.argwhere(ids >= 0)[0]
    target['position'][BAD, cable, slot, 0] = np.nan
    before = handle.read('position')['position']

    with pytest.raises(ValueError, match=r'coupling cable target: environments \[1\]'):
        handle.write(target=target)
    equal(handle.read('position')['position'], before)
    assert not handle.diverged().any()
    scene.step(1)
    assert np.isfinite(handle.read('position')['position']).all()


def _tied(device):
    """``(scene, sim)``: a cable tied to rigid bodies. On the simulator the cable of ``_scene``. A cable body of
    ``add_deformable`` runs on the simulator and on trainium only (docs/topics/cable.md), so on cpu the cable-rigid
    link is attached directly (``ns.coupling.Link('cable', 'rigid', ...)``, which runs on the reference device);
    ``scene.step`` is then ``sim.step``."""
    if device == 'cpu':
        sim = _attached()
        return SimpleNamespace(step=sim.step), sim
    return _scene(device)


@pytest.mark.parametrize('device', ['cpu', pytest.param('simulator', marks=pytest.mark.simulator)])
def test_body_pose_that_is_not_finite_holds_the_row(device):
    """A body velocity that is not finite in one environment does not stop the batch (the wrench merge refuses a
    non-finite body pose): the row keeps its cable grid and puts no load on its body, ``diverged()`` does not name
    it (it is the rigid state), the other environment steps as it would without it, and Sim.reset recovers it."""
    scene, sim = _tied(device)
    clean_scene, clean = _tied(device)
    scene.step(2)
    clean_scene.step(2)
    speed = sim.read('qvel')['qvel']
    speed[BAD] = np.nan
    sim.write(qvel=speed)
    handle = sim.solver('coupling')
    before = handle.read('position')['position']

    scene.step(1)
    clean_scene.step(1)
    after = handle.read('position', 'qfrc_coupling')
    expected = clean.solver('coupling').read('position', 'qfrc_coupling')
    equal(after['position'][BAD], before[BAD])
    equal(after['qfrc_coupling'][BAD], 0)
    assert not handle.diverged().any()
    for name in ('position', 'qfrc_coupling'):
        assert_allclose(after[name][0], expected[name][0], rtol=1e-6, atol=1e-7, err_msg=name)

    sim.reset([BAD])
    scene.step(1)
    assert np.isfinite(sim.read('qvel')['qvel']).all()
    assert np.isfinite(handle.read('position')['position']).all()
