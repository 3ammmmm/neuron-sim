import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation
from neuron_sim.actuation.core.general_actuator_restart import restore_general_actuator, save_general_actuator
from neuron_sim.actuation.wiring import general_actuator_restart
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep="0.125"/>
    <worldbody><body><joint name="x" type="slide"/><geom size="1"/></body></worldbody>
    <actuator><general joint="x" dyntype="integrator"/><motor joint="x" ctrlrange="-1 1"/>
    <general joint="x" dyntype="filter" dynprm="0.5" actearly="true"/></actuator></mujoco>"""
IDS = [50, 20, 80]


def test_general_actuator_restart_tool():
    sim = Sim(XML, 4, 'reference')
    sim.attach(actuation.Options(drive='general'))
    sim.write(ctrl=np.array([[2, -1, 3], [1, 0.5, -2], [0, 0, 1], [-1, 2, 0.5]], np.float32))
    sim.step(2)
    archive = sim.tool('general_actuator_restart', action='save', actuator_id=IDS)
    assert archive == save_general_actuator(sim._model, sim._data, IDS, committed=True)
    saved = sim.read('act', 'ctrl')
    sim.write(ctrl=np.full((4, 3), 0.25, np.float32))
    sim.step(3)
    target = sim._data
    expected = restore_general_actuator(sim._model, archive, target, IDS, env_ids=[2, 0], restore_ctrl=True)
    restored = sim.tool('general_actuator_restart', action='restore', actuator_id=IDS, archive=archive,
                        env_ids=[2, 0], restore_ctrl=True)
    current = sim.read('act', 'ctrl')
    for name in ('act', 'ctrl'):
        assert_array_equal(restored[name], getattr(expected, name), strict=True)
        assert_array_equal(current[name], getattr(expected, name), strict=True)
        assert_array_equal(current[name][[2, 0]], saved[name][[2, 0]], strict=True)


def test_general_actuator_restart_refuses_device_batch():
    sim = Sim(XML, 1, 'reference')
    with pytest.raises(ValueError, match="'trainium'"):
        general_actuator_restart.run(sim, 'trn', 'save', IDS)
