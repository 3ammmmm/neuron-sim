"""The simulator kernel cases of mpm_pressure_work, launched on the NeuronCore."""

import numpy as np
import pytest

from tests.mpm.thermal.test_mpm_pressure_work import *  # noqa: F401,F403
from tests.mpm.thermal.test_mpm_pressure_work import compare, kernel_scene, mpm_pressure_work
from tests.support.chip_rerun_cases import trainium_module  # noqa: F401

CHIP_RERUN = True

# The simulator case compares this scene bit for bit. On the NeuronCore (measured 2026-12-27) one float32 of
# the 'constant' scene differs by one ulp from NumPy (15.816426 against 15.816425, relative 6.0e-8 < eps), the
# rounding of the device arithmetic; the chip case holds the scene to the kernel tolerance of test_pressure_work
# (compare: 16 eps of the scale) and keeps every exact check of the case.
del test_nki_broadcast_and_index  # noqa: F821


@pytest.mark.simulator
def test_nki_broadcast_and_index_trainium():
    from neuron_sim.mpm.thermal.mpm_pressure_work import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data = kernel_scene('constant', 1)
    data.update(reference_pressure=4, thermal_pressure_coefficient=0, bulk_modulus=0)
    data['node_index'][0, 0, 0] = -1
    data['weight_gradient'][0, 0, 0] = 0
    with _testing.simulator_only():
        result = device.run(**data)
    expected = mpm_pressure_work(**data)
    for got, ref in zip(result, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype.kind != 'f':
            np.testing.assert_array_equal(got, ref, strict=True)
    compare(result, expected, data, 1)
    data['weight_gradient'][0, 0, 0, 2] = 1
    with pytest.raises(IndexError, match='outside grid'):
        device.run(**data)
