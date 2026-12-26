import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry


def test_drive_common_shaft_advances_shared_shafts_in_step():
    shaft_id = np.array([0, -1, 0])
    constants = dict(gear=np.array([8, 1, -5], np.float32), rotor_inertia=np.float32(.001),
                     load_inertia=np.float32(.3), rotor_damping=np.float32(.002), load_damping=np.float32(.05))
    rng = np.random.default_rng(109)
    shaft = rng.uniform(-3, 3, (NENV, 1)).astype(np.float32)
    load = rng.uniform(-1, 1, (NENV, 1)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_common_shaft', shaft_id=shaft_id, **constants),),
                                 initial={'drive_common_shaft_shaft_velocity': shaft}))
    solver = sim.solver('actuation')
    solver.write(drive_common_shaft_load_torque=load)
    sim.step()
    c = constants
    expected = ops.reference('drive_common_shaft')(
        shaft, c['load_inertia'], load, shaft_id, c['gear'], c['rotor_inertia'], before['actuator_force'], TIMESTEP,
        enabled=np.asarray(True), fixed=np.asarray(False), rotor_damping=c['rotor_damping'],
        load_damping=c['load_damping'])
    state = solver.read()
    for field in ('shaft_velocity', 'shaft_acceleration', 'support_torque', 'rotor_velocity', 'reaction_torque',
                  'drive_power', 'transmitted_power'):
        assert_array_equal(state[f'drive_common_shaft_{field}'], getattr(expected, field))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], before['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], before['qfrc_actuator'])
