import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import implicit_pd_ball as wire_ball
from neuron_sim.actuation.wiring import pd_law
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import start
from tests.actuation.wiring.test_pose_implicit_pd import unit

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="ball" name="ball"/><geom type="box" size=".2 .1 .05" mass="2"/>
<body pos=".3 0 0"><joint type="hinge" name="hinge" axis="0 0 1"/><geom size=".05" mass=".5"/></body>
</body></worldbody><actuator><motor joint="hinge" gear="2"/></actuator></mujoco>'''


NAME = 'implicit_pd_ball'
BOUNDS = dict(force_min=np.float32(-6), force_max=np.float32(6))
STATE = tuple(f'{NAME}_{field}' for field in ('rotation_error', 'force', 'valid'))


def ball_case(options=None, device='reference'):
    """A ball joint carrying a hinged arm with one motor, in a fixed state."""
    sim = Sim(XML, NENV, device)
    sim.attach(actuation.Options() if options is None else options)
    rng = np.random.default_rng(13)
    sim.write(qpos=np.concatenate((unit(rng, (NENV,)), rng.uniform(-.5, .5, (NENV, 1)).astype(np.float32)), axis=1),
              qvel=rng.uniform(-1, 1, (NENV, 4)).astype(np.float32),
              ctrl=rng.uniform(-1, 1, (NENV, 1)).astype(np.float32))
    return sim


def law_inputs():
    """Targets, gains and per-axis switches of the one ball joint, one row per environment."""
    rng = np.random.default_rng(3)
    return {f'{NAME}_target_qpos': unit(rng, (NENV,))[:, None],
            f'{NAME}_target_qvel': rng.uniform(-.5, .5, (NENV, 1, 3)).astype(np.float32),
            f'{NAME}_kp': rng.uniform(5, 40, (NENV, 1, 3)).astype(np.float32),
            f'{NAME}_kd': rng.uniform(.5, 4, (NENV, 1, 3)).astype(np.float32),
            f'{NAME}_enabled': np.array([[[True, True, True]], [[True, False, True]],
                                         [[False, False, False]]])[:NENV]}


def law_options(inputs, **bounds):
    """Options with implicit PD and ``pd_law=implicit_pd_ball``."""
    response = np.broadcast_to(np.eye(4, dtype=np.float32), (NENV, 4, 4)).copy()
    return actuation.Options(implicit_pd=actuation.ImplicitPD(mass_response=response, initial=inputs),
                             pd_law=ops.Use(NAME, **(bounds or BOUNDS)))


def stepped(device, inputs=None):
    """The law state, ``qfrc_actuator`` and the state after one step with the law on ``device``."""
    sim = ball_case(law_options(law_inputs() if inputs is None else inputs), device)
    sim.step()
    return {**sim.solver('actuation').read(), **sim.read('qfrc_actuator', 'qpos', 'qvel')}


def test_implicit_pd_ball_drives_ball_joint_in_step():
    name = NAME
    inputs = law_inputs()
    bounds = BOUNDS
    before = start(ball_case)
    sim = ball_case(law_options(inputs))
    sim.step()
    load = before['qfrc_applied'] + before['qfrc_actuator']
    error, _, force, _, valid = ops.reference(name)(
        np.ascontiguousarray(before['M'][:, :3, :3]), before['qpos'][:, :4], before['qvel'][:, :3],
        inputs[f'{name}_target_qpos'][:, 0], inputs[f'{name}_target_qvel'][:, 0], inputs[f'{name}_kp'][:, 0],
        inputs[f'{name}_kd'][:, 0], load[:, :3], TIMESTEP, enabled=inputs[f'{name}_enabled'][:, 0], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_rotation_error'][:, 0], error)
    assert_array_equal(state[f'{name}_force'][:, 0], force)
    assert_array_equal(state[f'{name}_valid'][:, 0], valid)
    expected = before['qfrc_actuator'].copy()
    expected[:, :3] += force
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], expected)


def test_implicit_pd_ball_has_a_device_build():
    assert pd_law.has_device_build(wire_ball)
    sim = ball_case(law_options(law_inputs()))
    item = pd_law.declared(sim._model)
    assert not item.implementation.host     # the simulator and trainium run the kernel, not the reference


def test_device_build_refuses_bounds_per_environment():
    sim = ball_case(law_options(law_inputs()))
    item = pd_law.declared(sim._model)
    names = {field: f'{NAME}_{field}' for field in ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled',
                                                     'rotation_error', 'force', 'valid')}
    with pytest.raises(ValueError, match='a scalar or one value per axis'):
        wire_ball.build(sim._model, item.binding, names, dict(force_min=np.full((NENV, 3), -1, np.float32)))
    with pytest.raises(ValueError, match='force_min <= force_max'):
        wire_ball.build(sim._model, item.binding, names, dict(force_min=np.float32(1), force_max=np.float32(0)))


@pytest.mark.simulator
def test_implicit_pd_ball_runs_its_kernel_in_the_simulator_step():
    expected = stepped('reference')
    actual = stepped('sim')
    assert_array_equal(actual[STATE[2]], expected[STATE[2]])
    for name in (*STATE[:2], 'qfrc_actuator', 'qpos', 'qvel'):
        assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-5, err_msg=name)
