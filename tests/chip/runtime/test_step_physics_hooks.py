"""Resident two-step dispatch and accounting, including disabled and reset paths."""

import numpy as np
import pytest

from neuron_sim.runtime.step_extension import enable, read_state, reset
from neuron_sim.runtime.extension.step_physics_hooks import body_override, coupled_acceleration, material_response, tgs
from neuron_sim.sim import Sim
from tests.solver.tgs.test_coupling_solve import COUPLING
from tests.runtime.extension.test_position_material import CONTACT, bodies, names
from tests.runtime.test_step_extension_behaviour import XML
from tests.support.extension_case_runner import measure

pytestmark = pytest.mark.chip


def _measure(sim, count, required):
    sample = measure(sim, count, required)
    allocations = sim._recorder.allocation_report()
    executions = len(sample['execute_seconds'])
    assert allocations['totals']['calls'] == executions
    for name in required:
        assert 0 < allocations['segments'][name]['sbuf_allocated'] <= 212984


def test_resident():
    count = 128
    sim = Sim(XML, count, 'trn')
    sim.forward()
    assert 'com_pos' in names() and 'body_override_com_pos' not in names()
    initial = bodies(count)
    enable(sim, body_override(), tgs(substeps=2), **initial)
    sim.write(qvel=np.ones((count, 1), np.float32))
    sim.step()
    np.testing.assert_array_equal(sim.read('time')['time'], .5)
    _measure(sim, count, ['body_override_com_pos', 'tgs_integrated_solve'])
    assert 'integrate_euler' not in names() and 'com_pos' not in names()
    assert names().count('tgs_integrated_solve') == 1
    result = sim.read('subtree_com', 'qpos', 'time')
    np.testing.assert_array_equal(result['subtree_com'][:, 1, 0], initial['body_ipos'][:, 1, 0])
    np.testing.assert_array_equal(result['qpos'], 1.)
    np.testing.assert_array_equal(result['time'], 1.)
    before = sim.read('qpos', 'qvel', 'time', 'qacc_warmstart')
    sim.forward()
    for name, value in sim.read(*before).items():
        np.testing.assert_array_equal(value, before[name])
    reset(sim, [0])
    np.testing.assert_array_equal(sim.read('time')['time'], np.arange(count) != 0)
    np.testing.assert_array_equal(read_state(sim)['body_ipos'], initial['body_ipos'])


def test_material_load():
    sim = Sim(CONTACT, 7, 'trn')
    enable(sim, *material_response(), COUPLING, coupled_acceleration(),
           geom_material=np.full((7, 2, 2), .5, np.float32))
    sim.write(qvel=np.full((7, 1), -2., np.float32))
    sim.step()
    np.testing.assert_array_equal(sim.read('efc_aref')['efc_aref'], 6.)
    np.testing.assert_array_equal(sim.read('qfrc_smooth')['qfrc_smooth'], -2.)
    sim.write(qvel=np.zeros((7, 1), np.float32), qpos=np.ones((7, 1), np.float32))
    _measure(sim, 7, ['material_response_step', 'material_response_rows', 'velocity_load', 'coupled_acceleration'])
    np.testing.assert_array_equal(sim.read('qfrc_smooth')['qfrc_smooth'], 0.)
    np.testing.assert_array_equal(read_state(sim)['turn'], 2.)
    np.testing.assert_array_equal(read_state(sim)['restitution_target'], 0.)
    reset(sim, [1])
    np.testing.assert_array_equal(read_state(sim)['turn'][:, 0], [2, 0, 2, 2, 2, 2, 2])
