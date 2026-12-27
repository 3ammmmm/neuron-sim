"""cloth_moisture_enthalpy on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_moisture_enthalpy as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['reverse', 'shared', 'relay', 'dry', 'disabled', 'empty', 7, 129])
def test_transport(level, case, tmp_path):
    with on_chip():
        kernel_cases.test_transport(level, case, tmp_path)
