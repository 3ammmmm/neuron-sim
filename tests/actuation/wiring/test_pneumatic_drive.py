import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_pneumatic_drive_gives_piston_force_in_step():
    constants = dict(dead_volume=np.float32(.002), piston_area=np.array([.003, .004, .005], np.float32),
                     inlet_area=np.float32(3e-6), exhaust_area=np.float32(4e-6),
                     supply_pressure=np.array([600000, 365000, 160000], np.float32),
                     supply_temperature=np.float32(340), exhaust_pressure=np.float32(90000),
                     back_pressure=np.array([110000, 270000, 350000], np.float32), ambient=np.float32(293),
                     conductance=np.float32(.01))
    rng = np.random.default_rng(122)
    mass = rng.uniform(.0028, .0032, (NENV, 3)).astype(np.float32)
    temperature = rng.uniform(290, 320, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('pneumatic_drive', **constants),),
                                 initial={'pneumatic_drive_mass': mass, 'pneumatic_drive_temperature': temperature}))
    sim.step()
    expected = ops.reference('pneumatic_drive')(
        mass, temperature, before['actuator_force'], before['actuator_length'], before['actuator_length'],
        before['actuator_moment'], TIMESTEP, **constants)
    state = sim.solver('actuation').read()
    for field in ('mass', 'temperature', 'pressure', 'mass_in', 'mass_out', 'valid'):
        assert_array_equal(state[f'pneumatic_drive_{field}'], getattr(expected, field))
    assert_array_equal(state['pneumatic_drive_length'], before['actuator_length'])
    assert state['pneumatic_drive_started'].all()
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
