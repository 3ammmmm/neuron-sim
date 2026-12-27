"""relative_body_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``evaluate`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_relative_body_view import (  # noqa: F401
    evaluate, test_homogeneous_transform, test_mixed, test_moving_frame, test_permutation, test_rebind,
    test_selection, test_unselected_nan,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('evaluate', ['nki'], indirect=True, ids=['chip'])]


@pytest.mark.parametrize(('nbody', 'nslot'), [(0, 3), (1, 1), (9, 5)])
def test_nki_public_view(evaluate, nbody, nslot):  # noqa: F811
    """The public entry against the reference exactly, the cases that launch (no slots launches nothing and stays
    with the simulator test); ``evaluate`` only carries the module's parametrization."""
    from tests.sensors.observation import test_relative_body_view as cases
    cases.test_nki_public_view(nbody, nslot)
