import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.primitives.support import reference as support
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import START

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body pos="0 .2 0"><joint name="shoulder" type="hinge" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1"/>
<body pos=".3 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .25 0 0" size=".03" mass=".6"/>
<body pos=".25 0 0"><joint type="hinge" axis="1 0 0"/><geom size=".04" mass=".3"/></body></body></body>
<body pos="0 -.2 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1"/>
<body pos=".3 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .25 0 0" size=".03" mass=".6"/>
<body pos=".25 0 0"><joint type="hinge" axis="1 0 0"/><geom size=".04" mass=".3"/></body></body></body>
</worldbody><actuator><motor joint="shoulder" gear="1"/></actuator></mujoco>'''
HANDS = np.array([3, 6])


def unit(rng, shape):
    quat = rng.normal(size=(*shape, 4))
    return (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)


def arm_case(options=None):
    """Two three-hinge arms, one shoulder motor, in a fixed state."""
    sim = Sim(XML, NENV, 'reference')
    sim.attach(actuation.Options() if options is None else options)
    rng = np.random.default_rng(17)
    sim.write(qpos=rng.uniform(-.6, .6, (NENV, 6)).astype(np.float32),
              qvel=rng.uniform(-1, 1, (NENV, 6)).astype(np.float32),
              ctrl=rng.uniform(-1, 1, (NENV, 1)).astype(np.float32))
    return sim


def arm_start():
    """The state the law sees, with body Jacobians at the hand origins and a symmetric inverse inertia."""
    sim = arm_case()
    sim.forward()
    model, data = sim._model, sim._data
    jacp, jacr = support.jac(model, data, data.xpos[:, HANDS], HANDS)
    mass = support.full_m(model, data)
    inverse = np.linalg.inv(mass.astype(np.float64))
    response = ((inverse + inverse.swapaxes(1, 2)) / 2).astype(np.float32)
    return {**sim.read(*START, 'xpos', 'xquat'), 'M': mass, 'jac': np.concatenate((jacp, jacr), axis=-1),
            'response': response}


def test_pose_implicit_pd_adds_task_force_in_step():
    name = 'pose_implicit_pd'
    rng = np.random.default_rng(5)
    before = arm_start()
    body = int(HANDS[1])
    inputs = {f'{name}_target_xpos': (before['xpos'][:, body] + rng.uniform(-.05, .05, (NENV, 3))).astype(np.float32),
              f'{name}_target_xquat': unit(rng, (NENV,)),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, 6)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 6)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 6)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, 6), bool)}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(actuation.Options(
        implicit_pd=actuation.ImplicitPD(mass_response=before['response'], initial=inputs),
        pd_law=ops.Use(name, body=body, **bounds)))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, body], before['xquat'][:, body], before['jac'][:, 1], before['qvel'], before['response'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_xquat'], inputs[f'{name}_target_vel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_error'], result.error)
    assert_array_equal(state[f'{name}_feedback'], result.feedback)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
