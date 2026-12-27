"""sensor_acc_mixed_writeback on a NeuronCore: the simulator cases, each kernel launch on the device."""

import numpy as np
import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.core import test_sensor_acc_mixed_writeback as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('order,nenv', [('joint-contact-frame', 7), ('frame-contact-joint', 129),
                                        ('contact-joint-frame', 1)])
def test_mixed_writeback(order, nenv, tmp_path, record_property):
    cases.test_mixed_writeback(order, nenv, 'nki', np.float32, tmp_path, record_property)
