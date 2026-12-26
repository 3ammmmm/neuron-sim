import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.actuation.drives.test_drive_joint_init import inputs

XML = """<mujoco><option timestep="0.25"/>
    <worldbody><body><joint name="x" type="slide"/><joint name="y" axis="0 1 0"/><geom size="0.5"/></body></worldbody>
    <actuator><motor joint="x"/><motor joint="y" gear="-0.5"/><motor joint="x" gear="2"/></actuator></mujoco>"""
SIMULATION = ('actuator_moment', 'qvel', 'timestep')


def _leaves(value):
    if isinstance(value, tuple):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def test_drive_joint_init_tool():
    sim = Sim(XML, 7, 'reference')
    sim.write(qvel=np.column_stack((np.linspace(-1, 2, 7), np.linspace(1, -0.5, 7))).astype(np.float32))
    sim.forward()
    data = inputs(np.float32, 7)
    data['mode'][1::3, 0] = 1
    result = sim.tool('drive_joint_init', **{name: value for name, value in data.items() if name not in SIMULATION})
    state = sim.read('actuator_moment', 'qvel')
    expected = ops.reference('drive_joint_init')(**{**data, **state, 'timestep': 0.25})
    for actual, wanted in zip(_leaves(result), _leaves(expected), strict=True):
        assert_array_equal(actual, wanted, strict=True)
