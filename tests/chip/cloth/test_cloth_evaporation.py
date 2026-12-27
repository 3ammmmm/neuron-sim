"""cloth_evaporation on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_evaporation as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['two_sides', 'dry', 'depleted', 'thermostat', 'zero_dt', 'inactive', 'collapsed', 'saturated', 'one_side', 'cold', 'mixed_dt', 'masked_face', 'repeated', 'shared', 'two_steps', 'tail'])
def test_evaporation(level, case, tmp_path):
    with on_chip():
        kernel_cases.test_evaporation(level, case, tmp_path)
