"""sensor_digitizer on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_sensor_digitizer as cases
from tests.sensors.models.test_sensor_digitizer import test_grouped_batches  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', cases.CASES)
def test_device(case):
    from neuron_sim.sensors.models.sensor_digitizer import kernel as device

    kernel = device.build(6)
    cases.exercise(case, kernel, kernel.simulate_batch)
