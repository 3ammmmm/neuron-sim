"""observation_history on a NeuronCore: the simulator sequences, device state fed back across frames."""

import numpy as np
import pytest

from neuron_sim.sensors.observation.observation_history.reference import observation_history as reference
from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_history import test_empty_read, test_sequence  # noqa: F401

pytestmark = pytest.mark.chip


def test_default_active_and_grouped_batches(on_chip):  # noqa: F811
    """The simulator test, with the launches counted on the device instead of in ``nki.simulate``."""
    from neuron_sim.sensors.observation.observation_history import kernel as history
    obs = np.arange(257 * 3, dtype=np.float32).reshape(257, 3)
    ring = np.full((257, 3, 3), np.nan, np.float32)
    args = obs, ring, np.arange(257, dtype=np.uint16) % 3, np.full(257, 3), [0, 2, 1]
    spec, data = history.bind(*args, reset_ids=[0, 256])
    kernel = history.build(spec, G=2)
    before = on_chip.launches
    actual = history.unpack(spec, kernel.simulate(data))
    assert on_chip.launches - before == 2
    for got, want in zip(actual, reference(*args, reset_ids=[0, 256]), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
