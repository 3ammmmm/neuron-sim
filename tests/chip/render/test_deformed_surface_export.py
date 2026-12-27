"""Expand deformed nodes into a triangle list with smooth normals and split tangent frames, on Trainium.

The simulator cases of tests/render/export/test_deformed_surface_export.py, launched on a NeuronCore.
``test_export`` counts simulator calls there; here it counts the launches on the chip.
"""

import numpy as np
import pytest

from tests.chip.render import entry
from tests.render.export import test_deformed_surface_export as cases

pytestmark = pytest.mark.chip


@pytest.mark.simulator
@pytest.mark.parametrize('case', cases.CASES)
def test_export(case):
    from neuron_sim.render.export.deformed_surface_export import kernel as surface

    count = 129 if case == 'mixed' else (1 if case in ('plane', 'fold') else 7)
    args = cases.scene(case, count)
    expected = cases.reference(*args)
    before = entry.launches()
    actual = surface.deformed_surface_export(*args)
    assert entry.launches() - before == (count + 127) // 128
    cases.kernel_check(actual, expected)
    if case == 'plane':
        np.testing.assert_array_equal(actual.handedness, 1)
        np.testing.assert_array_equal(actual.node_id, [0, 1, 2, 1, 0, 3])
        np.testing.assert_array_equal(actual.normal[..., :2], 0)
        np.testing.assert_array_equal(actual.tangent[..., 1:], 0)


entry.replay(cases.__name__, globals())
