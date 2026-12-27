"""cloth_evaporation on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_evaporation as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['two_sides', 'dry', 'depleted', 'thermostat', 'zero_dt', 'inactive', 'collapsed', 'saturated', 'one_side', 'cold', 'mixed_dt', 'masked_face', 'repeated', 'shared', 'two_steps', 'tail'])
def test_evaporation(level, case, tmp_path):
    with on_chip():
        kernel_cases.test_evaporation(level, case, tmp_path)
