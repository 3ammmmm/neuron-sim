import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.wiring import view_action_chunks
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_implicit_pd_restart import XML


def _timeline():
    chunks = ops.reference('view_action_chunks', 'ActionChunks')(2, 4, 2, np.float32)
    chunks.replace([0], [0], np.array([[[1, 2], [3, 4]]], np.float32), np.array([[.25, .5]], np.float32))
    return chunks


def test_view_action_chunks_tool():
    sim = Sim(XML, 2, 'reference')
    held = np.array([[5, 5], [7, 7]], np.float32)
    sim.write(ctrl=held)
    chunks, mirror = _timeline(), _timeline()
    for _ in range(3):
        time = sim.read('time')['time']
        result = sim.tool('view_action_chunks', chunks=chunks)
        view = ops.reference('view_action_chunks')(mirror, time)
        for actual, expected in zip(result['view'], view, strict=True):
            assert_array_equal(actual, expected, strict=True)
        expected_ctrl = np.where(view.valid[:, None], view.ctrl, held)
        assert_array_equal(sim.read('ctrl')['ctrl'], expected_ctrl, strict=True)
        held = expected_ctrl
        sim.step(2)


def test_view_action_chunks_error_names_public_device():
    time, ctrl = np.zeros(2, np.float32), np.zeros((2, 2), np.float32)
    with pytest.raises(TypeError, match="device 'cpu'"):
        view_action_chunks.run(time, ctrl, 'reference', chunks=object())
