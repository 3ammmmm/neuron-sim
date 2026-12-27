"""cloth_chamber_energy on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.loads import test_cloth_chamber_energy as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', ['compression', 'expansion', 'membrane', 'limit', 'reverse', 'disconnect', 'invalid-frame', 'internal', 'rewound', 'batch'])
def test_chamber(tmp_path, level, case):
    with on_chip():
        kernel_cases.test_chamber(tmp_path, level, case)
