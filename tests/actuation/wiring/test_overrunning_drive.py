import numpy as np

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_drive_notch_response import GEAR, ROTOR, load_side


def test_overrunning_drive_couples_rotor_one_way_in_step():
    direction = np.array([1, -1, 1], np.int8)
    limit = np.array([2, 1.5, 3], np.float32)
    constants = dict(gear=GEAR, rotor_inertia=ROTOR, direction=direction, torque_limit=limit)
    rotor = np.array([[4, -1, 0], [-2, 3, .5], [0, 0, 0]], np.float32)
    engaged = np.zeros((NENV, 3), bool)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('overrunning_drive', **constants),),
                                 initial={'overrunning_drive_rotor_velocity': rotor}))
    sim.step()
    invweight, applied = load_side(before, extra)
    expected = ops.reference('overrunning_drive')(
        rotor, extra['actuator_velocity'], before['actuator_force'], applied, invweight, engaged, TIMESTEP, GEAR,
        ROTOR, direction, limit)
    state = sim.solver('actuation').read()
    np.testing.assert_array_equal(state['overrunning_drive_engaged'], expected.history)
    for field, value in (('rotor_velocity', expected.rotor_velocity), ('impulse', expected.impulse),
                         ('load_velocity', expected.qvel)):
        np.testing.assert_allclose(state[f'overrunning_drive_{field}'], value, rtol=1e-5, atol=1e-6)
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], expected.qfrc_actuator, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(after['qfrc_actuator'], projected(before, after['actuator_force']), rtol=1e-6,
                               atol=1e-6)
