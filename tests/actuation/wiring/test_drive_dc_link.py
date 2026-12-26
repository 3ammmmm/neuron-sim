import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_dc_link_shares_link_charge_in_step():
    group_id = np.array([0, 0, -1])
    constant = MOTOR['torque_constant']
    limit = np.float32(48)
    constants = dict(capacitance=np.float32(.002), voltage_limit=limit, torque_constant=constant)
    sag = np.array([[47.9], [40], [0]], np.float32)
    supply = np.array([[.5, 0, 0], [0, .2, 0], [3, 3, 3]], np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_dc_link', group_id=group_id, **constants),),
                                 initial={'drive_dc_link_sag': sag}))
    solver = sim.solver('actuation')
    solver.write(drive_dc_link_supply_current=supply)
    sim.step()
    candidate = before['actuator_force']
    current = np.abs(candidate / constant)
    regen = candidate * extra['actuator_velocity'] < 0
    drive = np.where(regen, 0, current).astype(np.float32)
    expected = ops.reference('drive_dc_link')(limit - sag, constants['capacitance'], limit, group_id, supply, drive,
                                              np.where(regen, current, 0).astype(np.float32), TIMESTEP,
                                              connected=np.asarray(True))
    state = solver.read()
    assert_array_equal(state['drive_dc_link_sag'], limit - expected.voltage)
    assert_array_equal(state['drive_dc_link_drive_current'], expected.drive_current)
    assert_array_equal(state['drive_dc_link_regen_current'], expected.regen_current)
    assert_array_equal(state['drive_dc_link_shunt_current'], expected.shunt_current)
    rationed = (group_id >= 0) & (expected.drive_current != drive)
    force = np.where(rationed, np.sign(candidate) * np.abs(constant) * expected.drive_current, candidate)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
