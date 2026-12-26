import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import pd_actuator_allocation, pd_law
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_actuator_allocation_replaces_available_actuator_forces_in_step():
    name = 'pd_actuator_allocation'
    inputs = joint_inputs(name)
    available = np.array([[True, True, False], [True, False, True], [False, True, True]])[:NENV]
    inputs[f'{name}_available'] = available
    constants = dict(weight=np.array([1, 2, .5], np.float32), force_min=np.float32(-2), force_max=np.float32(2))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    slots = np.asarray(sim._model.actuator_outadr)
    moment = before['actuator_moment'][:, slots]
    ordinary = before['actuator_force'][:, slots]
    held = np.where(available, 0, ordinary)
    load = before['qfrc_applied'] + (moment.swapaxes(1, 2) @ held[..., None])[..., 0]
    target, force, _, unmet, delta_qvel = ops.reference(name)(
        before['M'], moment, before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'],
        inputs[f'{name}_target_qvel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, available=available,
        qfrc_applied=load, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_target'], target)
    assert_array_equal(state[f'{name}_unmet'], unmet)
    assert_array_equal(state[f'{name}_delta_qvel'], delta_qvel)
    after = np.where(available, force, ordinary)
    expected = before['actuator_force'].copy()
    expected[:, slots] = after
    result = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(result['actuator_force'], expected)
    assert_array_equal(result['qfrc_actuator'], np.einsum('euv,eu->ev', before['actuator_moment'], expected))


LIMITED = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="slide" name="a" axis="1 0 0" actuatorfrcrange="-3 3"/><geom size=".1" mass="1"/></body>
</worldbody><actuator><motor joint="a"/><motor joint="a"/></actuator></mujoco>'''


def test_pd_actuator_allocation_holds_the_limited_load_of_unused_actuators():
    """The unused motor pushes 4 on a joint limited to 3: the law holds 3, the load the step would commit."""
    sim = Sim(LIMITED, 2)
    sim.attach(actuation.Options())
    sim.write(ctrl=np.array([[4, -.5], [-4, .5]], np.float32))
    sim.forward()
    m, d = sim._model, sim._data
    available = np.array([[False, True], [False, True]])
    state = dict(target_qpos=np.ones((2, 1), np.float32), target_qvel=np.zeros((2, 1), np.float32),
                 kp=np.full((2, 1), 10, np.float32), kd=np.ones((2, 1), np.float32), available=available)
    _, result = pd_actuator_allocation.apply(m, d, state)
    held = np.array([[3], [-3]], np.float32)
    assert_array_equal(pd_law.actuator_load(m, d, available), held)
    slots = pd_law.outputs(m)
    unbounded = np.full(2, np.inf, np.float32)

    def expected(load):
        return ops.reference('pd_actuator_allocation')(
            pd_law.inertia(m, d), d.actuator_moment[:, slots], d.qpos, d.qvel, state['target_qpos'],
            state['target_qvel'], state['kp'], state['kd'], pd_law.timestep(m, d), available=available,
            force_min=-unbounded, force_max=unbounded, qfrc_applied=load)

    target, _, _, unmet, delta_qvel = expected(d.qfrc_applied + held)
    assert_array_equal(result['target'], target)
    assert_array_equal(result['unmet'], unmet)
    assert_array_equal(result['delta_qvel'], delta_qvel)
    raw = expected(d.qfrc_applied + np.array([[4], [-4]], np.float32))
    assert not np.array_equal(result['delta_qvel'], raw[4])


# the second motor is in group 2, which the model turns off
GROUP_OFF = '''<mujoco><option timestep="0.01" gravity="0 0 0" actuatorgroupdisable="2"/><worldbody>
<body><joint type="slide" name="a" axis="1 0 0"/><geom size=".1" mass="1"/></body>
</worldbody><actuator><motor joint="a"/><motor joint="a" gear="2" group="2"/></actuator></mujoco>'''


def test_law_gives_no_force_through_a_disabled_actuator_group():
    """Both motors are available; the one in the disabled group gets zero force, as in ordinary actuation."""
    sim = Sim(GROUP_OFF, 2)
    sim.attach(actuation.Options())
    sim.write(ctrl=np.array([[.5, 1], [-.5, -1]], np.float32))
    sim.forward()
    m, d = sim._model, sim._data
    assert m.opt.disableactuator == 1 << 2
    slots = pd_law.outputs(m)
    assert_array_equal(d.actuator_force[:, slots[1]], 0)
    assert_array_equal(pd_law.switched_on(m), [True, False])
    available = np.ones((2, 2), bool)
    state = dict(target_qpos=np.ones((2, 1), np.float32), target_qvel=np.zeros((2, 1), np.float32),
                 kp=np.full((2, 1), 10, np.float32), kd=np.ones((2, 1), np.float32), available=available)
    outputs, result = pd_actuator_allocation.apply(m, d, state)

    # the allocation counts only on the switched-on motor
    unbounded = np.full(2, np.inf, np.float32)
    on = np.array([[True, False], [True, False]])
    target, force, _, unmet, delta_qvel = ops.reference('pd_actuator_allocation')(
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.qpos, d.qvel, state['target_qpos'],
        state['target_qvel'], state['kp'], state['kd'], pd_law.timestep(m, d), available=on,
        force_min=-unbounded, force_max=unbounded, qfrc_applied=pd_law.actuator_load(m, d, on))
    assert np.all(force[:, 0] != 0)
    assert_array_equal(result['target'], target)
    assert_array_equal(result['unmet'], unmet)
    assert_array_equal(result['delta_qvel'], delta_qvel)
    assert_array_equal(outputs['actuator_force'][:, slots[1]], 0)
    assert_array_equal(outputs['actuator_force'][:, slots[0]], force[:, 0])
    assert_array_equal(outputs['qfrc_actuator'],
                       np.einsum('euv,eu->ev', d.actuator_moment, outputs['actuator_force']))

    # replace_forces itself never gives force to the disabled motor, whatever a law asks
    replaced = pd_law.replace_forces(m, d, available, np.full((2, 2), 3, np.float32))
    assert_array_equal(replaced['actuator_force'][:, slots], [[3, 0], [3, 0]])
    assert_array_equal(replaced['qfrc_actuator'], np.einsum('euv,eu->ev', d.actuator_moment,
                                                            replaced['actuator_force']))
