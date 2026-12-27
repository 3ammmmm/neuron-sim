"""Trainium: loads of moving spatial regions sampled over body points, checked against the NumPy reference as in the
simulator test."""

from unittest.mock import patch

import numpy as np
import pytest

from tests.rigid.loads import test_spatial_load_regions as simulated

pytestmark = pytest.mark.chip


@pytest.fixture
def execute():
    from neuron_sim.rigid.loads.spatial_load_regions import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def run(case, kernel=None):
        expected = simulated.spatial_load_regions(**case)
        for array in case.values():
            array.flags.writeable = False
        with _testing.trainium_only() as scope:
            data = device.bind(**case)
            if kernel is None:
                kernel = device.build(data.start.shape[1], data.body_id.shape[1], data.xpos.shape[1])
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            simulate = kernel.simulate_batch

            def launch(*inputs):
                outputs = simulate(*inputs)
                if 'active' in kernel.output_names:
                    assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
                return outputs

            with patch.object(kernel, 'simulate_batch', side_effect=launch) as dispatch:
                actual = kernel.simulate(data)
                assert dispatch.call_count == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        assert scope.launches == dispatch.call_count
        simulated._compare(actual, expected, case)
        return actual

    return run


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_poses_and_repeated_targets_on_trainium(execute, nenv):
    simulated.test_poses_and_repeated_targets(execute, nenv)


def test_moving_frame_and_com_on_trainium(execute):
    simulated.test_moving_frame_and_com(execute)


def test_box_boundaries_on_trainium(execute):
    simulated.test_box_boundaries(execute)


def test_overlap_and_integer_windows_on_trainium(execute):
    simulated.test_overlap_and_integer_windows(execute)


def test_inactive_and_rejected_batches_on_trainium(execute):
    simulated.test_inactive_and_rejected_batches(execute)
