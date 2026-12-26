"""Whole steps with explicit scalar drives on the reference and in the NKI simulator.
"""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from neuron_sim.actuation.core import step_explicit_actuator as api
from neuron_sim.runtime.step_extension import read_state
from neuron_sim.sim import Sim
from neuron_sim.actuation.core.explicit_actuator.static import Channel, Motor
from tests.actuation.core.test_explicit_actuator import XML, channels, check, scalar


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('variant', [False, True])
def test_step(device, variant):
    count = 129
    sim = Sim(XML, count, device)
    api.enable(sim, *channels(variant))
    rng = np.random.default_rng(981)
    sim.write(qpos=rng.uniform(-1, 1, (count, 1)).astype('f'), qvel=rng.uniform(-2, 2, (count, 1)).astype('f'))
    history = np.zeros((count, 3))
    gear = np.array([2., -1., 1., 1.])
    initial = sim.read('qpos', 'qvel')
    free_position, free_velocity = (initial[key].astype(float) for key in ('qpos', 'qvel'))
    trajectory_ratio = 0.
    for frame in range(6):
        if frame == 3:
            api.reset(sim, [0, 128])
            history[[0, 128]] = 0
            free_position[[0, 128]] = 0
            free_velocity[[0, 128]] = 0
        np.testing.assert_array_equal(read_state(sim)['explicit_history'], history)
        command = rng.uniform(-1.5, 1.5, (count, 4)).astype('f')
        command[:, 0] = (-1) ** frame * .5
        sim.write(ctrl=command)
        before = sim.read('qpos', 'qvel')
        position, velocity = (before[key].astype(float) for key in ('qpos', 'qvel'))
        free_force = np.array([scalar(action, gear * pos, gear * speed, queue, variant)[0]
                               for action, pos, speed, queue in zip(command.astype(float), free_position,
                                                                    free_velocity, history, strict=True)])
        free_force[:, 2] *= 3
        free_velocity += .01 * (free_force @ gear[:, None]) / 2
        free_position += .01 * free_velocity
        rows = [scalar(action, gear * pos, gear * speed, queue, variant)
                for action, pos, speed, queue in zip(command.astype(float), position, velocity, history, strict=True)]
        force, history = map(np.array, zip(*rows, strict=True))
        force[:, 2] *= 3
        generalized = force @ gear[:, None]
        updated = velocity + .01 * generalized / 2
        sim.step()
        steps = launcher.last_run()['steps']
        names = [step['segment'] for step in steps]
        assert names.index('explicit_actuator') < names.index('actuation') < names.index('acceleration')
        if device == 'sim':
            assert steps[names.index('explicit_actuator')]['execution'] == 'simulator'
        actual = sim.read('ctrl', 'actuator_force', 'qfrc_actuator', 'qacc', 'qvel', 'qpos')
        np.testing.assert_array_equal(actual['ctrl'], command)
        np.testing.assert_array_equal(read_state(sim)['explicit_history'], history)
        check(actual['actuator_force'], force)
        check(actual['qfrc_actuator'], generalized)
        check(actual['qacc'], generalized / 2)
        check(actual['qvel'], updated)
        check(actual['qpos'], position + .01 * updated)
        for name, reference in (('qpos', free_position), ('qvel', free_velocity)):
            bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
            trajectory_ratio = max(trajectory_ratio, np.max(np.abs(actual[name] - reference) / bound))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_preview_and_unconfigured(device):
    sim = Sim(XML, device=device)
    original = sim._model
    baseline = plan.build_plan(original)
    control = np.array([[.5, 0, 1, 0]], dtype='f')
    sim.write(ctrl=control)
    sim.forward()
    np.testing.assert_array_equal(sim.read('actuator_force')['actuator_force'], [[3.5, 0, 3, 0]])
    api.enable(sim, Channel(0, Motor(2, 4, 5)), Channel(2, delay=2))
    assert plan.build_plan(original) == baseline
    assert not any(step.name == 'explicit_actuator' for step in baseline.steps)
    sim.forward()
    sim.forward()
    np.testing.assert_array_equal(sim.read('actuator_force')['actuator_force'], [[1, 0, 0, 0]])
    np.testing.assert_array_equal(read_state(sim)['explicit_history'], [[0, 0]])
    sim.step(2)
    np.testing.assert_array_equal(sim.read('actuator_force')['actuator_force'][:, 2], [0])
    sim.step()
    np.testing.assert_array_equal(sim.read('actuator_force')['actuator_force'][:, 2], [3])


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_zero_delay_replaces_bias_before_force_limit(device):
    xml = XML.replace('gainprm="7"', 'gainprm="7" biastype="affine" biasprm="6 1 2" forcerange="-2 2"')
    sim = Sim(xml, 3, device)
    api.enable(sim, Channel(0, Motor(4, 8, 3, .25)))
    command = np.zeros((3, 4), dtype='f')
    command[:, 0] = [-2, .25, 2]
    sim.write(ctrl=command)
    sim.step()
    actual = sim.read('actuator_force', 'qfrc_actuator', 'qvel')
    expected = np.array([-2., .75, 2.])
    np.testing.assert_array_equal(actual['actuator_force'][:, 0], expected)
    np.testing.assert_array_equal(actual['qfrc_actuator'][:, 0], 2 * expected)
    check(actual['qvel'][:, 0], .01 * expected)
    np.testing.assert_array_equal(read_state(sim)['explicit_history'], np.zeros((3, 1)))
