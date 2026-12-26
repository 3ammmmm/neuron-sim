import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import pd_law
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="slide" name="a" axis="1 0 0" actuatorfrcrange="-3 3"/><geom size=".1" mass="1"/></body>
</worldbody><actuator><motor joint="a"/><motor joint="a"/></actuator></mujoco>'''


def test_replace_forces_keeps_joint_force_limits():
    sim = Sim(XML, 2)
    sim.attach(actuation.Options())
    sim.write(ctrl=np.array([[4, -.5], [-4, .5]], np.float32))
    sim.forward()
    m, d = sim._model, sim._data
    assert_array_equal(d.qfrc_actuator, [[3], [-3]])
    used = np.array([False, True])
    result = pd_law.replace_forces(m, d, used, np.array([[-2, -2], [2, 2]], np.float32))
    assert_array_equal(result['actuator_force'], [[4, -2], [-4, 2]])
    load = np.einsum('euv,eu->ev', d.actuator_moment, result['actuator_force'])
    assert_array_equal(result['qfrc_actuator'], np.clip(load, -3, 3))
    assert_array_equal(result['qfrc_actuator'], [[2], [-2]])


def test_actuator_load_keeps_joint_force_limits():
    """The held load of the actuators a law does not drive is limited as the step would commit it."""
    sim = Sim(XML, 2)
    sim.attach(actuation.Options())
    sim.write(ctrl=np.array([[4, -.5], [-4, .5]], np.float32))
    sim.forward()
    m, d = sim._model, sim._data
    assert_array_equal(pd_law.actuator_load(m, d, np.array([False, True])), [[3], [-3]])
    assert_array_equal(pd_law.actuator_load(m, d, np.array([True, False])), [[-.5], [.5]])
    assert_array_equal(pd_law.actuator_load(m, d, np.ones((2, 2), bool)), [[0], [0]])


def test_a_pd_law_never_runs_under_a_drive_law():
    """``replace_forces`` relies on this: ordinary actuation under a PD law is the standard operator."""
    cam = ops.Use('cam_profile_drive', actuators=np.array([0]), angle=np.array([0, .25, .5], np.float32),
                  lift=np.array([0, .05, 0], np.float32), slope=np.array([.2, -.1, .2], np.float32))
    pd = actuation.ImplicitPD(mass_response=np.ones((1, 1, 1), np.float32))
    with pytest.raises(ValueError, match='one drive per step'):
        actuation.Options(drive=cam, implicit_pd=pd, pd_law='pd_actuator_allocation')
