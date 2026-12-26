import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.primitives.support import reference as support
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case

START = ('qpos', 'qvel', 'qfrc_applied', 'qfrc_actuator', 'actuator_force', 'actuator_moment', 'time')


def start(build=case, **writes):
    """The state a PD law sees: the same state with ordinary actuation only, after forward."""
    sim = build()
    if writes:
        sim.write(**writes)
    sim.forward()
    return {'M': support.full_m(sim._model, sim._data), **sim.read(*START)}


def law(name, initial, response=None, **constants):
    """Options with implicit PD and the PD law ``name``; joint-space laws do not use mass_response."""
    if response is None:
        response = np.broadcast_to(np.eye(2, dtype=np.float32), (NENV, 2, 2)).copy()
    return actuation.Options(implicit_pd=actuation.ImplicitPD(mass_response=response, initial=initial),
                             pd_law=ops.Use(name, **constants) if constants else name)


def joint_inputs(name, enabled=None):
    """Per degree of freedom targets and gains of a joint-space law, with an optional enable mask."""
    rng = np.random.default_rng(7)
    inputs = {f'{name}_target_qpos': rng.uniform(-.3, .3, (NENV, 2)).astype(np.float32),
              f'{name}_target_qvel': rng.uniform(-.5, .5, (NENV, 2)).astype(np.float32),
              f'{name}_kp': rng.uniform(5, 40, (NENV, 2)).astype(np.float32),
              f'{name}_kd': rng.uniform(.5, 4, (NENV, 2)).astype(np.float32)}
    if enabled is not None:
        inputs[f'{name}_enabled'] = np.broadcast_to(np.asarray(enabled, dtype=bool), (NENV, 2)).copy()
    return inputs


def test_implicit_pd_adds_joint_force_in_step():
    inputs = joint_inputs('implicit_pd')
    before = start()
    sim = case(law('implicit_pd', inputs))
    sim.step()
    _, _, force = ops.reference('implicit_pd_scalar')(
        before['M'].diagonal(axis1=1, axis2=2), before['qpos'], before['qvel'], inputs['implicit_pd_target_qpos'],
        inputs['implicit_pd_target_qvel'], inputs['implicit_pd_kp'], inputs['implicit_pd_kd'],
        before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP)
    assert_array_equal(sim.solver('actuation').read('implicit_pd_force')['implicit_pd_force'], force)
    after = sim.read('qfrc_actuator', 'actuator_force')
    assert_array_equal(after['qfrc_actuator'], before['qfrc_actuator'] + force)
    assert_array_equal(after['actuator_force'], before['actuator_force'])


@pytest.mark.simulator
def test_implicit_pd_launches_its_kernel_on_the_simulator():
    inputs = joint_inputs('implicit_pd')
    before = start()
    sim = case(law('implicit_pd', inputs), device='sim')
    sim.step()
    kernel = ops.build('implicit_pd', sim._model)
    expected = ops.launch(
        kernel, device='sim', inertia=before['M'].diagonal(axis1=1, axis2=2).reshape(-1, 1),
        qpos=before['qpos'].reshape(-1, 1), qvel=before['qvel'].reshape(-1, 1),
        target_qpos=inputs['implicit_pd_target_qpos'].reshape(-1, 1),
        target_qvel=inputs['implicit_pd_target_qvel'].reshape(-1, 1), kp=inputs['implicit_pd_kp'].reshape(-1, 1),
        kd=inputs['implicit_pd_kd'].reshape(-1, 1),
        qfrc_applied=(before['qfrc_applied'] + before['qfrc_actuator']).reshape(-1, 1),
        timestep=np.full((before['qpos'].size, 1), TIMESTEP, np.float32))['actuator_force'].reshape(NENV, 2)
    force = sim.solver('actuation').read('implicit_pd_force')['implicit_pd_force']
    np.testing.assert_allclose(force, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + force,
                               rtol=1e-5, atol=1e-5)
