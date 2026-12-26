import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_preload_balance.reference import PreloadState
from neuron_sim.sim import Sim

XML = """<mujoco>
    <worldbody><body><joint name="x" type="slide"/><joint name="y" axis="0 1 0"/><geom size="0.5"/></body></worldbody>
    <actuator><motor joint="x"/><motor joint="x" gear="-1"/><motor joint="y" gear="2"/></actuator></mujoco>"""


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_drive_preload_balance_tool(device):
    sim = Sim(XML, 4, device)
    sim.write(qpos=np.array([[0.25, -0.5], [0, 0], [-1, 0.75], [0.5, 1]], np.float32))
    sim.forward()
    target = np.array([[6, -2], [0, 3], [-3, 1], [8, -4]], np.float32)
    stiffness = np.array([4, 2, 6], np.float32)
    force_max = np.array([9, 4, np.inf], np.float32)
    result, selected = sim.tool('drive_preload_balance', target=target, stiffness=stiffness, force_max=force_max,
                                env_ids=[3, 0, 1])
    state = sim.read('qpos', 'actuator_moment')
    zero = PreloadState(*(np.zeros(shape, np.float32) for shape in [(4, 3)] * 4 + [(4, 2)] * 2 + [(4,)]))
    expected, mask = ops.reference('drive_preload_balance')(zero, state['qpos'], target, state['actuator_moment'],
                                                            stiffness, force_max=force_max, env_ids=[3, 0, 1])
    assert_array_equal(selected, mask, strict=True)
    for actual, wanted in zip(result, expected, strict=True):
        if device == 'reference':
            assert_array_equal(actual, wanted, strict=True)
        else:
            np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)
