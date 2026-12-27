"""cloth_full_step on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_full_step as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
compiled = kernel_cases.compiled

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['level1'])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('scene', ['mixed', 'moving', 'stretch', 'fold', 'gust', 'paused', 'translated', 'collapsed', 'nonfinite'])
def test_two_frames(level, count, scene, compiled):
    with on_chip():
        kernel_cases.test_two_frames(level, count, scene, compiled)


@pytest.mark.parametrize('level', ['level1'])
@pytest.mark.parametrize('degenerate', [False, True])
def test_single_face(level, degenerate, compiled):
    with on_chip():
        kernel_cases.test_single_face(level, degenerate, compiled)


@pytest.mark.parametrize('level', ['level1'])
def test_isolated_nodes(level, compiled):
    with on_chip():
        kernel_cases.test_isolated_nodes(level, compiled)
