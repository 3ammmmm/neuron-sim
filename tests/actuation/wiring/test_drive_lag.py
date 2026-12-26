import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="slide" name="a" axis="1 0 0"/><geom size=".1" mass="2"/>
<body><joint type="slide" name="b" axis="0 1 0"/><geom size=".1" mass="1"/></body></body></worldbody>
<actuator>
<general joint="a" dyntype="filter" dynprm=".05" gainprm="4" ctrlrange="-1 1" actlimited="true" actrange="-1 1"/>
<general joint="b" dyntype="filter" dynprm=".1" gainprm="2" gear="-1" ctrlrange="-2 2"
 actlimited="true" actrange="-2 2"/>
<general joint="a" dyntype="filter" dynprm=".2" gainprm="3" biastype="affine" biasprm=".5 0 0"
 ctrlrange="-1 1" actlimited="true" actrange="-1 1"/>
</actuator></mujoco>'''
RANGES = np.array([[-1, 1], [-2, 2], [-1, 1]], np.float32)
NENV = 3
TIMESTEP = np.float32(0.01)
FIELDS = ('ctrl', 'act', 'qvel', 'actuator_length', 'actuator_moment', 'actuator_force', 'qfrc_actuator')


def case(options=None, device='reference'):
    """A simulation with three filter actuators on two slide joints, in a fixed state."""
    sim = Sim(XML, NENV, device)
    sim.attach(actuation.Options() if options is None else options)
    rng = np.random.default_rng(41)
    sim.write(qpos=rng.uniform(-.2, .2, (NENV, 2)).astype(np.float32),
              qvel=rng.uniform(-1, 1, (NENV, 2)).astype(np.float32),
              act=rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32),
              ctrl=rng.uniform(-1.5, 1.5, (NENV, 3)).astype(np.float32))
    return sim


def entry():
    """The fields the step's actuation sees: the same state without the drive chain, after forward."""
    sim = case()
    sim.forward()
    return sim.read(*FIELDS)


def projected(before, force):
    """Joint loads of ``force`` through the standard transmission (a drive law's force or an insert's).

    The model of ``case`` has no gravity compensation, no force range and no tendon or joint force
    limits, so that is the moment-weighted force, summed in the order the transmission sums it.
    """
    return np.einsum('euv,eu->ev', before['actuator_moment'], force)


def test_drive_lag_replaces_actuation():
    gain, bias = np.array([4, 2, 3], np.float32), np.array([0, 0, .5], np.float32)
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('drive_lag', tau_rise=np.float32(.05), tau_release=np.float32(.2),
                                                 gain=gain, bias=bias)))
    sim.step()
    expected = ops.reference('drive_lag')(before['act'], before['ctrl'], TIMESTEP, np.full(3, .05, np.float32),
                                          np.full(3, .2, np.float32), RANGES, RANGES, gain, bias)
    after = sim.read('act', 'ctrl', 'actuator_force', 'qfrc_actuator')
    assert_array_equal(after['act'], expected.act)
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    assert_array_equal(after['ctrl'], before['ctrl'])
