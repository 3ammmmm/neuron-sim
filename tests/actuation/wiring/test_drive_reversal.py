import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_reversal_applies_backlash_and_presliding_in_step():
    constants = dict(gap=np.array([.01, 0, .02], np.float32), stiffness=np.array([400, 300, 200], np.float32),
                     static_friction=np.array([.4, .3, .5], np.float32),
                     dynamic_friction=np.array([.3, .2, .4], np.float32),
                     stribeck_velocity=np.array([.1, .2, .1], np.float32), viscous=np.array([.05, .02, .1], np.float32))
    rng = np.random.default_rng(23)
    offset = rng.uniform(-.03, .03, (NENV, 3)).astype(np.float32)
    side = np.zeros((NENV, 3), np.int32)
    displacement = np.zeros((NENV, 3), np.float32)
    input_vel = rng.uniform(-1, 1, (NENV, 3)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_reversal', **constants),),
                                 initial={'drive_reversal_offset': offset}))
    solver = sim.solver('actuation')
    solver.write(drive_reversal_input_vel=input_vel)
    sim.step()
    c = constants
    expected = ops.reference('drive_reversal')(
        offset, input_vel - extra['actuator_velocity'], before['actuator_force'], side, displacement, TIMESTEP,
        c['gap'], c['stiffness'], c['static_friction'], c['dynamic_friction'], c['stribeck_velocity'], c['viscous'],
        before['actuator_moment'])
    state = solver.read()
    assert_array_equal(state['drive_reversal_side'], expected.side.astype(np.int32))
    for field in ('offset', 'displacement', 'friction_force', 'dissipation'):
        assert_array_equal(state[f'drive_reversal_{field}'], getattr(expected, field))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
