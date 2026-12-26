import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case, entry, projected


def test_actuator_parallel_elastic_adds_spring_force_in_step():
    constants = dict(stiffness=np.array([5, 0, 8], np.float32), rest_length=np.float32(-.05),
                     preload=np.float32(.1), force_min=np.float32(-2), force_max=np.float32(2))
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('actuator_parallel_elastic', **constants),)))
    sim.step()
    expected = ops.reference('actuator_parallel_elastic')(
        extra['M'], before['actuator_moment'], before['qvel'], before['actuator_length'], before['actuator_force'],
        timestep=TIMESTEP, qfrc_applied=extra['qfrc_applied'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['actuator_parallel_elastic_spring_force'], expected.spring_force)
    assert_array_equal(state['actuator_parallel_elastic_elastic_energy'], expected.elastic_energy)
    for name in ('drive_work', 'regen_work', 'load_work'):
        assert_array_equal(state[f'actuator_parallel_elastic_{name}'][:, 0], getattr(expected, name))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
