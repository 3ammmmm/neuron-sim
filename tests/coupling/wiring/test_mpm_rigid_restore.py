"""``sim.tool('mpm_rigid_restore', source=...)`` against ``mpm_rigid_restore.restore`` on the same link states."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import coupling
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports
from neuron_sim.coupling.mpm_rigid import mpm_rigid_restore as recovery
from neuron_sim.mpm.core import mpm_step_state
from neuron_sim.sim import Sim
from tests.coupling.mpm_rigid.test_mpm_rigid_ports import _scene
from tests.coupling.mpm_rigid.test_mpm_rigid_step_behaviour import XML


def attached(count, edit=None):
    """A reference Sim with the mpm-rigid link on the ``_scene`` exchange batch, after ``edit(data)``."""
    model, data = _scene(count)
    if edit is not None:
        edit(data)
    values = {spec.name: getattr(data, spec.name) for spec in mpm_rigid_ports.build(model).state}
    axes = mpm_step_state.build(model, count, np.float32).axes
    sim = Sim(XML, count, 'reference')
    sim.attach(coupling.Options(coupling.Link('mpm', 'rigid', values=values, axes=axes,
                                              local_anchor=np.zeros_like(data.point))))
    return sim


def batch(sim):
    """The exchange fields of ``sim`` on a fresh ``_scene`` model and batch."""
    model, data = _scene(sim._data.nenv)
    names = [spec.name for spec in mpm_rigid_ports.build(model).state]
    return model, data.replace(**sim.solver('coupling').read(*names)), names


def _swap(data):
    data.particle_id[:] = [4, 9]


def test_restore_into_this_sim():
    source = attached(3)
    source.step()
    target = attached(3, _swap)
    source_model, before, names = batch(source)
    model, current, _ = batch(target)
    expected = recovery.restore(source_model, before, model, current, env_ids=[103, 102])
    fields = target.tool('mpm_rigid_restore', source=source, env_ids=[103, 102])
    state = target.solver('coupling').read(*names)
    for name in names:
        assert_array_equal(fields[name], getattr(expected, name), err_msg=name)
        assert_array_equal(state[name], getattr(expected, name), err_msg=name)
    assert_array_equal(state['particle_position'][1:], before.particle_position[1:, ::-1])
    assert_array_equal(state['particle_position'][0], current.particle_position[0])


@pytest.mark.parametrize('source', [b'PK\x03\x04', 'exchange.npz', {'particle_position': np.zeros((3, 2, 3))}, None])
def test_restore_refuses_a_source_that_is_not_a_sim(source):
    """A file, its bytes or another tool's arrays: ValueError naming what source must be, the link unchanged."""
    target = attached(3)
    names = [spec.name for spec in mpm_rigid_ports.build(_scene(3)[0]).state]
    before = target.solver('coupling').read(*names)
    with pytest.raises(ValueError, match='source must be the Sim'):
        target.tool('mpm_rigid_restore', source=source)
    after = target.solver('coupling').read(*names)
    for name in names:
        assert_array_equal(after[name], before[name], err_msg=name)
