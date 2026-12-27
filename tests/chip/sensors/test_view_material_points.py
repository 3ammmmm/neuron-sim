"""view_material_points on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_material_points import (  # noqa: F401
    model, run, test_bad_environment, test_centripetal, test_fixed_and_welded, test_invalid_and_masked,
    test_mixed_roots, test_reorder_and_change_motion, test_single_point,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]


def test_nki_public_entry(run, model, monkeypatch):  # noqa: F811
    """The simulator test; ``run`` only carries the module's parametrization."""
    from tests.sensors.observation import test_view_material_points as cases
    cases.test_nki_public_entry(model, monkeypatch)
