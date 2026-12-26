import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.wiring import view_control_ownership
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_implicit_pd_restart import XML


def _arbiter():
    safe = np.array([[[0.], [-1.]], [[.5], [0.]]], np.float32)
    return ops.reference('view_control_ownership', 'ControlOwnership')(safe, 2)


def test_view_control_ownership_tool():
    command = ops.reference('view_control_ownership', 'ControlCommand')
    frames = [
        [command(0, 1, 0, 0, 0, 1, 3, np.array([3.], np.float32)),
         command(1, 0, 1, 0, 0, 2, 2, np.array([4.], np.float32))],
        [command(0, 1, 1, 0, 0, 0, 5, np.array([6.], np.float32))],
        [],
    ]
    sim = Sim(XML, 2, 'reference')
    ownership, mirror = _arbiter(), _arbiter()
    for commands in frames:
        now = np.rint(sim.read('time')['time'].astype(np.float64) / sim._model.opt.timestep).astype(np.int64)
        result = sim.tool('view_control_ownership', ownership=ownership, commands=commands)
        expected = mirror.step(now, commands)
        assert result['ownership'].reason == expected.reason
        for actual, value in zip(result['ownership'][:-1], expected[:-1], strict=True):
            assert_array_equal(actual, value, strict=True)
        assert_array_equal(sim.read('ctrl')['ctrl'], expected.ctrl.reshape(2, 2), strict=True)
        sim.step(2)


def test_view_control_ownership_error_names_public_device():
    time, ctrl = np.zeros(2, np.float32), np.zeros((2, 2), np.float32)
    with pytest.raises(TypeError, match="device 'cpu'"):
        view_control_ownership.run(time, ctrl, None, 'reference', ownership=object())
