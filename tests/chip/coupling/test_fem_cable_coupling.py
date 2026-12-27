"""fem_cable_coupling on a NeuronCore: the simulator cases of test_fem_cable_coupling.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; the simulator
test counts ``nki.simulate`` calls, this one counts the launches that reached the device.
"""

from unittest.mock import patch

import numpy as np
import pytest

from tests.coupling.deformable import test_fem_cable_coupling as cases
from tests.support.chip_launch import on_trainium

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case,count', [('shared', 1), ('axial', 7), ('release', 1), ('supports', 9),
                                        ('replay', 17), ('tail', 129)])
def test_coupling_on_trainium(case, count):
    from neuron_sim.coupling.deformable.fem_cable_coupling import kernel as coupling

    inputs = cases.kernel_scene(case, count)
    reference = inputs.copy()
    for step in range(2 if case in ('release', 'replay') else 1):
        expected = cases.numpy_ref.run(**reference)
        with patch.object(cases.numpy_ref, 'run', side_effect=AssertionError), on_trainium() as scope:
            actual = coupling.run(**inputs)
        assert scope.launches == (count + 127) // 128
        cases.kernel_check(actual, expected, reference)
        if case == 'axial':
            np.testing.assert_array_equal(actual.tension[:, 0], [0, 0, 0, 0, 2, 6, 8])
        if case == 'release':
            np.testing.assert_array_equal(actual.tension, [[0 if step else 4]])
            if step:
                assert actual.anchor_position[0, 0, 0] > 0
                np.testing.assert_array_equal(actual.fem_force, 0)
                np.testing.assert_array_equal(actual.cable_force, 0)
        for field in expected._fields[-4:]:
            inputs[field] = getattr(actual, field)
            reference[field] = getattr(expected, field)
