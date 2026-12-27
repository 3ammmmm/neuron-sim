"""cloth_chamber_energy on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.loads import test_cloth_chamber_energy as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['compression', 'expansion', 'membrane', 'limit', 'reverse', 'disconnect', 'invalid-frame', 'internal', 'rewound', 'batch'])
def test_chamber(tmp_path, level, case):
    with on_chip():
        kernel_cases.test_chamber(tmp_path, level, case)
