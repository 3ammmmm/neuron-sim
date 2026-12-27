"""joint_state_delta on a NeuronCore: the simulator cases, each kernel launch on the device.

The operator stays at status simulator: ``test_nki_single_hinge`` asks for -14 / 2 == -7 exactly, and on trn2 the
velocity comes out -6.9999995 (1 ulp; the divide is a refined reciprocal, and a second refinement step gave the same
value). The cases below, with the simulator tests' float32 bounds, pass on the chip.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_joint_state_delta as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case,count', [('addresses', 1), ('mixed', 129), ('cover', 7), ('near', 4), ('half', 4),
                                        ('zero', 9), ('dynamic', 17), ('tail', 129), ('empty', 7)])
def test_delta(case, count, tmp_path):
    cases.test_delta('nki', case, count, tmp_path)
