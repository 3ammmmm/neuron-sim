"""observation_validity on a NeuronCore: the simulator tests, each kernel launch on the device.

``launches`` is the simulator tests' fixture with its ``level1`` checks; the launch goes through
``Kernel.simulate_batch``, which ``on_chip`` sends to the device, instead of ``nki.simulate``.
"""

import numpy as np
import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_validity import (  # noqa: F401
    test_bad_arrivals, test_expiry_boundary, test_missing_and_corrupt_history, test_order_and_equal_replacement,
    test_reset_rollback_termination, test_three_frames_tail,
)

pytestmark = pytest.mark.chip


@pytest.fixture
def launches(monkeypatch):
    from neuron_sim.sensors.observation.observation_validity import kernel as device
    calls = []
    simulate = device.conv.Kernel.simulate_batch

    def launch(kernel, *args):
        assert kernel.sbuf_peak <= device.conv.CAPACITY
        outputs = simulate(kernel, *args)
        assert len(outputs) == 8
        for index in (3, 6):
            assert outputs[index].dtype == np.int32
            assert np.isin(outputs[index], (0, 1)).all()
        assert outputs[2].dtype == np.int32 and np.all((outputs[2] > 0) & (outputs[2] < 64))
        calls.append((args, outputs))
        return outputs

    monkeypatch.setattr(device.conv.Kernel, 'simulate_batch', launch)
    return calls
