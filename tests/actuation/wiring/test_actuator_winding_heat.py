import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_actuator_winding_heat_couples_winding_current_and_heat_in_step():
    windings = np.array([[0, 2]])
    electrical = dict(resistance=np.float32(1.5), inductance=np.array([[.02, .005], [.005, .03]], np.float32),
                      emf_constant=np.float32(.4), torque_constant=np.float32(.4), current_limit=np.float32(1.5))
    thermal = dict(reference_temperature=np.float32(20), temperature_coeff=np.float32(.004),
                   capacity=np.array([5, 8], np.float32), ambient=np.float32(25), conductance=np.float32(.5),
                   coupling=np.array([[0, .2], [.2, 0]], np.float32), onset=np.float32(80), cutoff=np.float32(120))
    rng = np.random.default_rng(43)
    current = rng.uniform(-.5, .5, (NENV, 1, 2)).astype(np.float32)
    temperature = rng.uniform(25, 110, (NENV, 1, 2)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('actuator_winding_heat', windings=windings, **electrical,
                                                  **thermal),),
                                 initial={'actuator_winding_heat_current': current,
                                          'actuator_winding_heat_temperature': temperature}))
    sim.step()
    expected = ops.reference('actuator_winding_heat')(
        before['actuator_moment'][:, windings], before['qvel'], current, temperature,
        before['actuator_force'][:, windings], electrical['resistance'], electrical['inductance'], TIMESTEP,
        electrical['emf_constant'], electrical['torque_constant'], electrical['current_limit'], **thermal)
    state = sim.solver('actuation').read()
    assert_array_equal(state['actuator_winding_heat_current'], expected.current)
    assert_array_equal(state['actuator_winding_heat_temperature'], expected.temperature)
    assert_array_equal(state['actuator_winding_heat_current_limit'], expected.current_limit)
    assert_array_equal(state['actuator_winding_heat_bad'][:, 0], expected.bad_env)
    force = before['actuator_force'].copy()
    force[:, windings] = expected.actuator_force
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
