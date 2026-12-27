"""cloth_full_step on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.core import test_cloth_full_step as kernel_cases
from tests.cloth.core.test_cloth_full_step import compiled  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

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
