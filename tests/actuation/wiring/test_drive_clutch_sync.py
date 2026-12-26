import numpy as np

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_drive_notch_response import ROTOR, load_side


def test_drive_clutch_sync_couples_flywheel_to_load_in_step():
    limit = np.array([2, 1, 3], np.float32)
    rise, fall = np.array([20, 30, 10], np.float32), np.array([40, 30, 20], np.float32)
    constants = dict(rotor_inertia=ROTOR, torque_limit=limit, rise=rise, fall=fall)
    rotor = np.array([[5, -2, 1], [0, 3, -4], [2, 2, 2]], np.float32)
    pressure = np.full((NENV, 3), .2, np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_clutch_sync', **constants),),
                                 initial={'drive_clutch_sync_rotor_velocity': rotor,
                                          'drive_clutch_sync_pressure': pressure}))
    sim.step()
    invweight, _ = load_side(before, extra)
    expected = ops.reference('drive_clutch_sync')(
        rotor, extra['actuator_velocity'], pressure, before['actuator_force'], TIMESTEP, ROTOR,
        (1 / invweight).astype(np.float32), limit, rise, fall)
    state = sim.solver('actuation').read()
    np.testing.assert_array_equal(state['drive_clutch_sync_locked'], expected.locked)
    for field, value in (('rotor_velocity', expected.rotor_velocity), ('pressure', expected.history),
                         ('work', expected.dissipated_work), ('load_velocity', expected.qvel)):
        np.testing.assert_allclose(state[f'drive_clutch_sync_{field}'], value, rtol=1e-5, atol=1e-6)
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], expected.actuator_force, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(after['qfrc_actuator'], projected(before, after['actuator_force']), rtol=1e-6,
                               atol=1e-6)
