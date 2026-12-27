"""instance_pixel_view on a NeuronCore: the simulator tests, each kernel launch on the device.

``check`` is the simulator tests' fixture with its comparison unchanged; each batch is launched with
``Kernel.simulate_batch``, which ``on_chip`` sends to the device.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_instance_pixel_view import (  # noqa: F401
    reference, test_adjacent_wide_ids, test_background, test_corner, test_extent, test_kernel_multicamera,
    test_missing_depth, test_split_and_runtime_remap,
)

pytestmark = pytest.mark.chip


@pytest.fixture
def check():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.instance_pixel_view import kernel

    leaves = {}

    def compare(labels, depth, owners, queries):
        args = labels, depth, np.asarray(owners, np.int64), np.asarray(queries, np.int64)
        spec, data = kernel.bind(*args)
        if spec not in leaves:
            leaves[spec] = kernel.build(spec)
        leaf = leaves[spec]
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = [leaf.simulate_batch(*inputs) for inputs in leaf.batches(data)]
        assert len(batches) == (data.nenv + 127) // 128
        expected = reference(*args)
        actual = []
        for name, parts in zip(leaf.writes, zip(*batches, strict=True), strict=True):
            goal = getattr(expected, name)
            value = np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
            assert value.dtype == goal.dtype and value.shape == goal.shape
            actual.append(value)
            if name not in ('centroid', 'depth_mean'):
                assert_array_equal(value, goal, err_msg=name)
                continue
            target = goal.astype(np.float64)
            ratio = abs(value - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
            assert ratio.max() <= 1
            empty = expected.pixel_count == 0 if name == 'centroid' else expected.depth_count == 0
            assert_array_equal(value[empty].view(np.uint32), goal[empty].view(np.uint32))
        return kernel.InstancePixelView(*actual)

    return compare
