import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_brake_blend_brakes_shared_shafts_in_step():
    shaft_id = np.array([0, 1, 0])
    shaft = np.array([0, 1, 0])
    constants = dict(inertia=np.array([.05, .02], np.float32),
                     speed=np.array([[0, .5, 2], [0, 1, 3], [0, .5, 2]], np.float32),
                     brake=np.array([[0, 1, 1.5], [0, .8, 1], [0, 1, 1.5]], np.float32),
                     friction_limit=np.float32(2), capacity=np.float32(.5), charge_limit=np.float32(3),
                     cutoff=np.float32(.05), efficiency=np.float32(.9))
    energy = np.random.default_rng(97).uniform(0, .4, (NENV, 1)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_brake_blend', shaft_id=shaft_id, **constants),),
                                 initial={'drive_brake_blend_energy': energy}))
    sim.step()
    velocity = extra['actuator_velocity'][:, [0, 1]]
    law = before['actuator_force']
    opposing = law * velocity[:, shaft] < 0
    c = constants
    expected = ops.reference('drive_brake_blend')(
        velocity, c['inertia'], shaft, np.where(opposing, np.abs(law), 0), c['speed'], c['brake'],
        c['friction_limit'], energy[:, 0], c['capacity'], c['charge_limit'], TIMESTEP,
        drive_force=np.where(opposing, 0, law), enabled=np.asarray(True), cutoff=c['cutoff'],
        efficiency=c['efficiency'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_brake_blend_energy'], expected.energy[:, None])
    for field in ('shaft_velocity', 'regen_force', 'friction_force', 'recovered_energy', 'heat', 'unmet_force'):
        assert_array_equal(state[f'drive_brake_blend_{field}'], getattr(expected, field))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
