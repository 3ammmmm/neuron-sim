"""cloth_edge_band on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_edge_band as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case,nenv,group', [('diagonal', 1, 1), ('corner', 1, 1), ('fixed', 7, 1), ('compression', 7, 1), ('preload', 7, 1), ('damping', 7, 1), ('collapsed', 33, 1), ('hole', 7, 1), ('rewound', 7, 1), ('separate', 7, 1), ('inactive', 7, 1), ('toggle', 7, 1), ('closed', 1, 1), ('mixed', 1, 1), ('tail', 129, 1), ('packed', 129, 2)])
def test_band(level, case, nenv, group, tmp_path):
    with on_chip():
        kernel_cases.test_band(level, case, nenv, group, tmp_path)


def test_public_entry():
    with on_chip():
        kernel_cases.test_public_entry()
