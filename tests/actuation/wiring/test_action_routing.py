import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.core.action_routing.reference import Route, Slot
from neuron_sim.sim import Sim

XML = """<mujoco><worldbody><body><joint name="hinge"/><geom size=".1"/></body></worldbody>
    <actuator><motor joint="hinge" ctrlrange="-2 3"/><velocity joint="hinge"/></actuator></mujoco>"""


def test_action_routing_tool():
    sim = Sim(XML, 3, 'reference')
    baseline = np.array([[0.5, -1], [1, 2], [-3, 0.25]], np.float32)
    sim.write(ctrl=baseline)
    model = sim._model
    motor, velocity = model.actuator_ctrladr
    routes = [Route(0, velocity, (-6, 4)), Route(1, motor)]
    slots = [Slot(), Slot('velocity')]
    action = np.array([[-1, 4], [1, -4], [0.5, 1]], np.float32)
    disabled = np.array([False, True])
    result = sim.tool('action_routing', action=action, routes=routes, slots=slots, disabled=disabled)
    bounds = np.full((model.nu, 2), [-np.inf, np.inf])
    limited = model.actuator_ctrllimited.astype(bool)
    bounds[model.actuator_ctrladr[limited]] = model.actuator_ctrlrange[limited]
    expected = ops.reference('action_routing')(action, baseline, routes, slots, bounds, disabled=disabled)
    for name, wanted in zip(('ctrl', 'clipped', 'valid'), expected, strict=True):
        assert_array_equal(result[name], wanted, strict=True)
    assert_array_equal(sim.read('ctrl')['ctrl'], expected[0], strict=True)
    sim.step()
    assert_array_equal(sim.read('ctrl')['ctrl'], expected[0], strict=True)
