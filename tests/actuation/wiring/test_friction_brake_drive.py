import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_friction_brake_drive_brakes_shafts_in_step():
    shaft_id = np.array([0, -1, 1])
    brakes = np.array([0, 2])
    constants = dict(inertia=np.array([.05, .02], np.float32), max_torque=np.array([2, 3], np.float32),
                     ambient=np.float32(25), capacity=np.float32(4), conductance=np.float32(.3),
                     onset=np.float32(150), cutoff=np.float32(300))
    rng = np.random.default_rng(67)
    temperature = rng.uniform(25, 250, (NENV, 2)).astype(np.float32)
    dissipated = rng.uniform(0, 5, (NENV, 2)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('friction_brake_drive', shaft_id=shaft_id, **constants),),
                                 initial={'friction_brake_drive_temperature': temperature,
                                          'friction_brake_drive_dissipated_energy': dissipated}))
    sim.step()
    c = constants
    expected = ops.reference('friction_brake_drive')(
        before['actuator_moment'][:, brakes], np.array([0, 1]), extra['actuator_velocity'][:, brakes],
        c['inertia'], np.maximum(before['actuator_force'][:, brakes], 0), c['max_torque'], temperature, TIMESTEP,
        c['ambient'], c['capacity'], c['conductance'], c['onset'], c['cutoff'], dissipated_energy=dissipated,
        enabled=np.asarray(True))
    state = sim.solver('actuation').read()
    assert_array_equal(state['friction_brake_drive_temperature'], expected.temperature)
    assert_array_equal(state['friction_brake_drive_dissipated_energy'], expected.dissipated_energy)
    assert_array_equal(state['friction_brake_drive_heat'], expected.heat)
    force = before['actuator_force'].copy()
    force[:, brakes] = expected.actuator_force
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
