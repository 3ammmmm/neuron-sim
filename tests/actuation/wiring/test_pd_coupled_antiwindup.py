import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import pd_coupled_antiwindup, pd_law
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start
from tests.actuation.wiring.test_implicit_pd_energy_budget import replaced
from tests.actuation.wiring.test_pd_actuator_allocation import GROUP_OFF


def test_pd_coupled_antiwindup_replaces_available_forces_and_carries_integral_in_step():
    name = 'pd_coupled_antiwindup'
    inputs = joint_inputs(name)
    available = np.array([[True, True, False], [True, False, True], [True, True, True]])[:NENV]
    integral = np.array([[.2, -.1, 0], [-.4, 0, .3], [.1, .1, -.2]], np.float32)[:NENV]
    inputs.update({f'{name}_available': available, f'{name}_integral': integral,
                   f'{name}_ki': np.full((NENV, 3), 4, np.float32)})
    constants = dict(backcalc=np.float32(1.5), weight=np.array([1, 2, .5], np.float32), force_min=np.float32(-2),
                     force_max=np.float32(2))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    slots = np.asarray(sim._model.actuator_outadr)
    moment = before['actuator_moment'][:, slots]
    held = np.where(available, 0, before['actuator_force'][:, slots])
    load = before['qfrc_applied'] + (moment.swapaxes(1, 2) @ held[..., None])[..., 0]
    result = ops.reference(name)(
        before['M'], moment, before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'],
        inputs[f'{name}_target_qvel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, integral,
        inputs[f'{name}_ki'], constants['backcalc'], force_min=constants['force_min'],
        force_max=constants['force_max'], available=available, weight=constants['weight'], qfrc_applied=load)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_integral'], result.next_integral)
    assert_array_equal(state[f'{name}_target'], result.target)
    assert_array_equal(state[f'{name}_unmet'], result.unmet)
    assert_array_equal(state[f'{name}_delta_qvel'], result.delta_qvel)
    expected = replaced(before, slots, available, result.actuator_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], expected['qfrc_actuator'])


def test_pd_coupled_antiwindup_neither_allocates_to_nor_winds_up_a_disabled_actuator_group():
    """Both motors are available; the one in the disabled group gets no command and its integral holds."""
    sim = Sim(GROUP_OFF, 2)
    sim.attach(actuation.Options())
    sim.write(ctrl=np.array([[.5, 1], [-.5, -1]], np.float32))
    sim.forward()
    m, d = sim._model, sim._data
    assert_array_equal(pd_law.switched_on(m), [True, False])
    slots = pd_law.outputs(m)
    integral = np.array([[.2, -.3], [-.1, .4]], np.float32)
    state = dict(target_qpos=np.ones((2, 1), np.float32), target_qvel=np.zeros((2, 1), np.float32),
                 kp=np.full((2, 1), 10, np.float32), kd=np.ones((2, 1), np.float32),
                 ki=np.full((2, 2), 4, np.float32), available=np.ones((2, 2), bool), integral=integral)
    backcalc = np.float32(1.5)
    outputs, result = pd_coupled_antiwindup.apply(m, d, state, backcalc=backcalc)

    # the law counts only on the switched-on motor
    unbounded = np.full(2, np.inf, np.float32)
    on = np.array([[True, False], [True, False]])
    expected = ops.reference('pd_coupled_antiwindup')(
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.qpos, d.qvel, state['target_qpos'],
        state['target_qvel'], state['kp'], state['kd'], pd_law.timestep(m, d), integral, state['ki'], backcalc,
        force_min=-unbounded, force_max=unbounded, available=on, qfrc_applied=pd_law.actuator_load(m, d, on))
    assert np.all(expected.actuator_force[:, 0] != 0)
    assert_array_equal(result['target'], expected.target)
    assert_array_equal(result['unmet'], expected.unmet)
    assert_array_equal(result['delta_qvel'], expected.delta_qvel)
    assert_array_equal(result['integral'], expected.next_integral)
    # the disabled motor's integral holds
    assert_array_equal(result['integral'][:, 1], integral[:, 1])
    assert_array_equal(outputs['actuator_force'][:, slots[1]], 0)
    assert_array_equal(outputs['actuator_force'][:, slots[0]], expected.actuator_force[:, 0])
    assert_array_equal(outputs['qfrc_actuator'],
                       np.einsum('euv,eu->ev', d.actuator_moment, outputs['actuator_force']))
