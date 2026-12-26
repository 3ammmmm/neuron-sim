import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry


def test_reversible_drive_energy_advances_rotors_in_step():
    constants = dict(inertia=np.array([.02, .05, .01], np.float32), gear=np.array([10, -4, 6], np.float32),
                     drive_efficiency=np.float32(.8), backdrive_efficiency=np.float32(.6),
                     recovery_limit=np.float32(.01))
    rng = np.random.default_rng(89)
    rotor = rng.uniform(-20, 20, (NENV, 3)).astype(np.float32)
    external = rng.uniform(-2, 2, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('reversible_drive_energy', **constants),),
                                 initial={'reversible_drive_energy_rotor_velocity': rotor}))
    solver = sim.solver('actuation')
    solver.write(reversible_drive_energy_external_torque=external)
    sim.step()
    c = constants
    expected = ops.reference('reversible_drive_energy')(
        rotor, before['actuator_force'], external, TIMESTEP, c['inertia'], c['gear'], c['drive_efficiency'],
        c['backdrive_efficiency'], recovery_limit=c['recovery_limit'])
    state = solver.read()
    for field in ('rotor_velocity', 'load_torque', 'motor_work', 'load_work', 'kinetic_change',
                  'transmission_loss', 'recoverable_energy'):
        assert_array_equal(state[f'reversible_drive_energy_{field}'], getattr(expected, field))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], before['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], before['qfrc_actuator'])
