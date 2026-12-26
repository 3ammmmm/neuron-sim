"""TOUCH admission is backed by real post-solve execution."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader, plan
from neuron_sim.sim import Sim
from neuron_sim.types import DisableBit, SensorType
from tests.sensors.core.test_sensor_touch import check

XML = '''<mujoco><option solver="CG" iterations="2" ls_iterations="4"><flag island="disable"/></option>
  <worldbody><geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .0625"><joint name="slide" type="slide" axis="0 0 1"/>
      <geom size=".125" mass="1"/><site name="pad" size=".25"/>
    </body></worldbody><sensor><touch site="pad"/></sensor></mujoco>'''


def test_touch_stage_and_disable():
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    steps = plan.build_plan(model).steps
    names = [step.name for step in steps]
    assert names.count('sensor_touch') == 1
    assert names.index('solve_cg') < names.index('sensor_touch') < names.index('check_state')
    assert steps[names.index('sensor_touch')].stage == 'acceleration'
    disabled = replace(model, opt=replace(model.opt, disableflags=model.opt.disableflags | DisableBit.SENSOR))
    assert not any(step.name == 'sensor_touch' for step in plan.build_plan(disabled).steps)


def test_sensor_bank_first_unsupported():
    upstream = mujoco.MjModel.from_xml_path(str(neuron_sim.asset('sensor/sensor.xml')))
    model = loader.put_model(upstream)
    with pytest.raises(plan.UnsupportedPlanError, match='TOUCH'):
        plan._sensors(model, plan.SENSOR_FAMILIES)
    names = [step.name for step in plan.build_plan(model).steps]
    assert names.index('range_scan') < names.index('sensor_touch')
    assert SensorType.TOUCH in model.sensor_type


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_forward_preserves_position_and_velocity_channels(device):
    xml = XML.replace('<touch site="pad"/>',
                      '<jointpos joint="slide"/><touch site="pad"/><jointvel joint="slide"/>')
    upstream = mujoco.MjModel.from_xml_string(xml)
    state = mujoco.MjData(upstream)
    state.qpos[:] = .015625
    state.qvel[:] = -.125
    mujoco.mj_forward(upstream, state)
    assert state.sensordata[1] > 0
    sim = Sim(upstream, 1, device=device, dtype=np.float32)
    sim.reset(qpos=state.qpos[None].astype(np.float32), qvel=state.qvel[None].astype(np.float32))
    sim.forward()
    actual = sim.read('sensordata')['sensordata']
    check(actual, state.sensordata[None])
    np.testing.assert_array_equal(actual[0, [0, 2]], state.sensordata[[0, 2]])


@pytest.mark.parametrize('device,dtype', [('reference', np.float64), ('reference', np.float32),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
def test_forward_and_partial_reset(device, dtype):
    upstream = mujoco.MjModel.from_xml_string(XML)
    state = mujoco.MjData(upstream)
    mujoco.mj_forward(upstream, state)
    expected = np.tile(state.sensordata, (2, 1))
    assert expected[0, 0] > 0
    sim = Sim(upstream, 2, device=device, dtype=dtype)
    sim.forward()
    check(sim.read('sensordata')['sensordata'], expected)
    sim.reset([0], qpos=np.ones((1, 1), dtype=dtype))
    expected[0] = 0
    check(sim.read('sensordata')['sensordata'], expected)
    sim.forward()
    check(sim.read('sensordata')['sensordata'], expected)
