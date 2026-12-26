import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_shared_cooling_derates_force_limit_in_step():
    group = np.array([0, 1, 0])
    constants = dict(resistance=MOTOR['resistance'], winding_capacity=np.float32(2),
                     contact_resistance=np.float32(.5), sink_capacity=np.array([20, 10], np.float32),
                     conductance=np.float32(1), ambient=np.float32(25), force_limit=np.array([3, 2, 2.5], np.float32),
                     winding_onset=np.float32(80), winding_cutoff=np.float32(130), sink_onset=np.float32(60),
                     sink_cutoff=np.float32(100))
    rng = np.random.default_rng(61)
    winding = rng.uniform(25, 125, (NENV, 3)).astype(np.float32)
    sink = rng.uniform(25, 95, (NENV, 2)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_shared_cooling', group=group,
                                                  torque_constant=MOTOR['torque_constant'], **constants),),
                                 initial={'drive_shared_cooling_winding_temperature': winding,
                                          'drive_shared_cooling_sink_temperature': sink}))
    sim.step()
    expected = ops.reference('drive_shared_cooling')(winding, sink, before['actuator_force'] / MOTOR['torque_constant'],
                                                     TIMESTEP, group, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_shared_cooling_winding_temperature'], expected.winding_temperature)
    assert_array_equal(state['drive_shared_cooling_sink_temperature'], expected.sink_temperature)
    assert_array_equal(state['drive_shared_cooling_loss_power'], expected.loss_power)
    assert_array_equal(state['drive_shared_cooling_ambient_heat'], expected.ambient_heat)
    assert_array_equal(state['drive_shared_cooling_available_force'], expected.available_force)
    force = np.clip(before['actuator_force'], -expected.available_force, expected.available_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
