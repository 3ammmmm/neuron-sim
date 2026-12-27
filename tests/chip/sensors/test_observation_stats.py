"""observation_stats on a NeuronCore: the simulator tests, each kernel launch on the device.

``launch`` is the simulator tests' fixture with the checks of its ``nki`` branch; the launch goes through
``runtime.executor.launch``, which ``on_chip`` sends to the device, instead of ``nki.simulate``.
"""

import numpy as np
import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_stats import (  # noqa: F401
    test_all_masked, test_bad_rows, test_channel_boundary, test_constant, test_continuous, test_counter_overflow,
    test_cross_block_bad_row, test_empty, test_eval_freeze, test_exact_large_count, test_frozen_large_frame,
    test_full_block, test_late_first_valid, test_partial_history, test_row_clip, test_single_history, test_tail,
    test_zero_clip,
)

pytestmark = pytest.mark.chip


@pytest.fixture
def launch():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime import executor
    calls = []

    def run(kernel, *args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert tuple(arg.shape for arg in args) == kernel.shapes
        assert tuple(arg.dtype for arg in args) == kernel.dtypes
        calls.append(kernel.segment)
        actual = executor.launch(kernel, *args)
        for flag in actual[-2:]:
            assert flag.dtype == np.int32 and ((flag == 0) | (flag == 1)).all()
        assert not actual[-2][args[1] == 0].any()
        np.testing.assert_array_equal(actual[-3][actual[-2] == 0], 0.)
        assert not actual[-1][~args[1].any(axis=2)].any()
        return actual

    yield run
    assert calls and set(calls) == {'observation_stats'}
