import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.drives.drive_power_window.reference import WindowState
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_power_window_limits_window_energy_in_step():
    slots = np.array([[0, 2], [1, -1]])
    constants = dict(window=np.float32(.025), energy_limit=np.float32(.002), regen_budget=np.float32(.05))
    ring = np.zeros((NENV, 2, 4), np.float32)
    duration = ring.copy()
    duration[:, :, 3] = .01
    drive = np.random.default_rng(83).uniform(0, .1, (NENV, 2, 4)).astype(np.float32) * (duration > 0)
    cursor = np.zeros((NENV, 2), np.int32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_power_window', group_slots=slots, capacity=4,
                                                  **constants),),
                                 initial={'drive_power_window_duration': duration, 'drive_power_window_drive': drive}))
    sim.step()
    expected = ops.reference('drive_power_window')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], slots,
        WindowState(duration, drive, ring, cursor), TIMESTEP, constants['window'], constants['energy_limit'],
        regen_budget=constants['regen_budget'], enabled=np.asarray(True))
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_power_window_duration'], expected.state.duration)
    assert_array_equal(state['drive_power_window_drive'], expected.state.drive)
    assert_array_equal(state['drive_power_window_regen'], expected.state.regen)
    assert_array_equal(state['drive_power_window_cursor'], expected.state.cursor)
    assert_array_equal(state['drive_power_window_available_energy'], expected.available_energy)
    assert_array_equal(state['drive_power_window_drive_energy'], expected.drive_energy)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.power.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.power.actuator_force))
