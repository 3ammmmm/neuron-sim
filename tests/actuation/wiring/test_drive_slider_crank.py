import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="hinge" name="crank" axis="0 0 1"/><geom size=".1" mass="2"/>
<body><joint type="slide" name="b" axis="0 1 0"/><geom size=".1" mass="1"/></body></body></worldbody>
<actuator>
<motor joint="crank" ctrlrange="-5 5"/>
<general joint="b" gainprm="2" ctrlrange="-2 2"/>
</actuator></mujoco>'''
NENV = 4
GEOMETRY = dict(crank=np.float32(.5), rod=np.float32(2), offset=np.float32(.1), branch=np.float32(1),
                stroke=np.array([1.6, 2.3], np.float32), forcerange=np.array([-3, 4], np.float32))


def _case(options=None):
    sim = Sim(XML, NENV)
    sim.attach(actuation.Options() if options is None else options)
    rng = np.random.default_rng(53)
    sim.write(qpos=rng.uniform(-3, 3, (NENV, 2)).astype(np.float32),
              qvel=rng.uniform(-2, 2, (NENV, 2)).astype(np.float32),
              ctrl=rng.uniform(-6, 6, (NENV, 2)).astype(np.float32))
    return sim


def test_drive_slider_crank_replaces_transmission():
    plain = _case()
    plain.forward()
    before = plain.read('actuator_force', 'actuator_moment', 'qfrc_actuator')
    sim = _case(actuation.Options(drive=ops.Use('drive_slider_crank', actuators=np.array([0]), **GEOMETRY)))
    start = sim.read('qpos', 'qvel')
    sim.step()
    expected = ops.reference('drive_slider_crank')(start['qpos'][:, [0]], start['qvel'][:, [0]],
                                                   before['actuator_force'][:, [0]], *GEOMETRY.values(),
                                                   np.float32(.01))
    moment = before['actuator_moment'].copy()
    moment[:, 0] = 0
    qfrc = (moment.swapaxes(1, 2) @ before['actuator_force'][..., None])[..., 0]
    qfrc[:, 0] += expected.qfrc_actuator[:, 0]
    force = before['actuator_force'].copy()
    force[:, 0] = expected.actuator_force[:, 0]
    after = sim.read('actuator_force', 'qfrc_actuator')
    state = sim.solver('actuation').read()
    assert_array_equal(after['actuator_force'], force)
    np.testing.assert_allclose(after['qfrc_actuator'], qfrc, rtol=1e-6, atol=1e-6)
    for field, value in (('length', expected.actuator_length), ('moment', expected.actuator_moment),
                         ('velocity', expected.actuator_velocity), ('work', expected.work),
                         ('lower', expected.lower), ('upper', expected.upper), ('valid', expected.valid)):
        assert_array_equal(state[f'drive_slider_crank_{field}'], value)
