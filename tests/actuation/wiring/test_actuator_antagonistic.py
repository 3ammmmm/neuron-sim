import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.primitives.support import reference as support
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def loads():
    """Joint inertia, applied force and actuator velocity the step's actuation sees."""
    sim = case()
    sim.forward()
    return {'M': support.full_m(sim._model, sim._data), **sim.read('qfrc_applied', 'actuator_velocity')}


def test_actuator_antagonistic_solves_pair_tension_in_step():
    pair = np.array([0, 2])
    constants = dict(pair=pair, rest_length=np.float32(-.1), kp=np.float32(20), kd=np.float32(2),
                     preload=np.float32(.5), force_max=np.float32(4))
    differential = np.full((NENV, 1), .3, np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('actuator_antagonistic', **constants),)))
    solver = sim.solver('actuation')
    solver.write(actuator_antagonistic_differential=differential)
    sim.step()
    expected = ops.reference('actuator_antagonistic')(
        extra['M'], before['actuator_moment'][:, pair], before['actuator_length'][:, pair],
        extra['actuator_velocity'][:, pair], constants['rest_length'], constants['kp'], constants['kd'],
        constants['preload'], differential[:, 0], TIMESTEP, force_max=constants['force_max'],
        qfrc_applied=extra['qfrc_applied'])
    state = solver.read()
    assert_array_equal(state['actuator_antagonistic_tension'], expected.tension)
    assert_array_equal(state['actuator_antagonistic_active'], expected.active)
    assert_array_equal(state['actuator_antagonistic_delta_qvel'], expected.delta_qvel)
    force = before['actuator_force'].copy()
    force[:, pair] = -expected.tension
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
