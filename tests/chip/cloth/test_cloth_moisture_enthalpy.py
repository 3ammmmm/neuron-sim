"""cloth_moisture_enthalpy on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_moisture_enthalpy as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['reverse', 'shared', 'relay', 'dry', 'disabled', 'empty', 7, 129])
def test_transport(level, case, tmp_path):
    with on_chip():
        kernel_cases.test_transport(level, case, tmp_path)
