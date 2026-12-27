"""sensor_crosstalk_randomization on a NeuronCore: the simulator tests, each kernel launch on the device.

``run`` is the simulator tests' fixture with the launch and mask checks of its compiled branch; the launch is
``Kernel.simulate_batch``, which ``on_chip`` sends to the device.
"""

from unittest.mock import patch

import numpy as np
import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_sensor_crosstalk_randomization import (  # noqa: F401
    _check, test_cycle, test_invalid_sources, test_kernel_identity_without_groups, test_overflow,
    test_shared_redraw_and_hold, test_strict_saturation, test_tail, test_wide_cancellation,
)

pytestmark = pytest.mark.chip


@pytest.fixture
def run():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.sensor_crosstalk_randomization import kernel
    model = None

    def launch(case):
        nonlocal model
        before = {key: array.tobytes() for key, array in case.items()}
        dimensions, data = kernel.bind(**case)
        if model is None:
            model = dimensions
        assert dimensions.sizes == model.sizes
        np.testing.assert_array_equal(dimensions.groups, model.groups)
        leaf = kernel.build(model)
        assert leaf is kernel.build(model) and 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = (data.nenv + 127) // 128
        device = leaf.simulate_batch

        def checked(*args):
            outputs = device(*args)
            for mask in outputs[1:3]:
                assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
            return outputs

        with patch.object(leaf, 'simulate_batch', side_effect=checked) as execute:
            result = leaf.simulate(data)
        assert execute.call_count == batches
        assert before == {key: array.tobytes() for key, array in case.items()}
        actual = tuple(getattr(result, name) for name in kernel.BINDING.writes)
        _check(actual, case)
        return actual

    return launch
