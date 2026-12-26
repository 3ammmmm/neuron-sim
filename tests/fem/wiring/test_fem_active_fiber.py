import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.errors import OptionsError
from neuron_sim.fem.solver import OPERATORS
from neuron_sim.runtime import attach
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML

CONSTANTS = dict(direction=np.array([1, 0, 0], np.float32), stiffness=np.float32(50), contraction=np.float32(.2),
                 tau=np.float32(.05), ctrl=np.float32(1), enabled=True)


def _sim(mesh, data, constants):
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_active_fiber', **constants),)))
    return sim


def _expected(mesh, entry, stiffness, ctrl=None):
    fiber = ops.reference('fem_active_fiber')
    ctrl = np.ones_like(entry['activation']) if ctrl is None else ctrl
    activation, force = [], []
    for env in range(len(entry['position'])):
        row = slice(env, env + 1)
        result = fiber(mesh.reference, mesh.tets, entry['position'][row], np.broadcast_to(CONSTANTS['direction'], (2, 3)),
                       np.full(2, stiffness, np.float32), np.full(2, .2, np.float32), np.full(2, .05, np.float32),
                       ctrl[row], entry['activation'][row], entry['dt'][env, 0],
                       fixed=entry['fixed'][row], enabled=entry['valid'][row])
        activation.append(result.activation)
        force.append(result.nodal_force)
    return np.concatenate(activation), np.concatenate(force)


def test_fem_active_fiber_term():
    mesh, data = _case()
    sim = _sim(mesh, data, CONSTANTS)
    solver = sim.solver('fem')
    entry = solver.read()
    assert not np.any(entry['activation'])
    assert_array_equal(entry['fiber_ctrl'], np.ones_like(entry['activation']))
    activation, force = _expected(mesh, entry, 50)
    assert np.any(activation) and np.any(force)
    attach.call(sim, 'fem', 'fem_active_fiber', OPERATORS['fem_active_fiber'], CONSTANTS)
    state = solver.read('activation', 'external_force')
    assert_array_equal(state['activation'], activation)
    assert_array_equal(state['external_force'], force)

    stepped = _sim(mesh, data, CONSTANTS)
    stepped.step()
    written = _sim(mesh, data, {**CONSTANTS, 'stiffness': np.float32(0)})
    written.solver('fem').write(external_force=force)
    written.step()
    actual, expected = stepped.solver('fem').read(), written.solver('fem').read()
    for name in ('activation', 'position', 'velocity', 'reaction'):
        assert_array_equal(actual[name], expected[name], err_msg=name)
    assert not np.any(actual['external_force'])


def test_fem_active_fiber_follows_written_ctrl():
    """fiber_ctrl is a term field: a control written before a step is the one the activation relaxes toward."""
    mesh, data = _case()
    sim = _sim(mesh, data, CONSTANTS)
    solver = sim.solver('fem')
    ctrl = np.zeros_like(solver.read('fiber_ctrl')['fiber_ctrl'])
    ctrl[:, 0], ctrl[:, 1] = .25, np.linspace(0, 1, len(ctrl), dtype=np.float32)
    solver.write(fiber_ctrl=ctrl)
    entry = solver.read()
    activation = _expected(mesh, entry, 50, ctrl)[0]
    assert not np.array_equal(activation, _expected(mesh, entry, 50)[0])
    sim.step()
    state = solver.read('activation', 'fiber_ctrl')
    assert_array_equal(state['activation'], activation)
    assert_array_equal(state['fiber_ctrl'], ctrl)

    ctrl[:] = 0
    solver.write(fiber_ctrl=ctrl)
    entry = solver.read()
    sim.step()
    assert_array_equal(solver.read('activation')['activation'], _expected(mesh, entry, 50, ctrl)[0])


def test_configure_refuses_the_ctrl_seed_and_names_fiber_ctrl():
    """ctrl only seeds fiber_ctrl at attach: Sim.configure refuses it and names the term field to write."""
    mesh, data = _case()
    sim = _sim(mesh, data, CONSTANTS)
    with pytest.raises(OptionsError, match='fiber_ctrl') as error:
        sim.configure('fem_active_fiber', ctrl=np.float32(0))
    assert isinstance(error.value, ValueError)
    assert "sim.solver('fem').write" in str(error.value)
    sim.configure('fem_active_fiber', stiffness=np.float32(10))
