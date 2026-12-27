"""cloth_cyclic_damage on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.core import test_cloth_cyclic_damage as kernel_cases
from tests.cloth.core.test_cloth_cyclic_damage import launch  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
@pytest.mark.parametrize(('case', 'count', 'path'), [('hold', 1, [1.25, 1.25, 1.5]), ('reverse', 1, [1.5, 1.25, 0.75]), ('axes', 7, [1.2, 0.9]), ('oblique', 7, [1.15, 0.85]), ('shared', 7, [1.3, 0.8]), ('reset', 7, [1.4, 0.7, 1.1]), ('cycles', 7, [1.25, 0.75, 1.1, 0.9, 1.3]), ('tail', 129, [1.3, 0.8]), ('degenerate', 7, [1.2, 0.0]), ('saturation', 1, [2.0, 0.5])])
def test_path(launch, case, count, path):
    with on_chip():
        kernel_cases.test_path(launch, case, count, path)
