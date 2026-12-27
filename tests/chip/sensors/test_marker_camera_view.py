"""marker_camera_view on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_marker_camera_view as cases
from tests.sensors.models.test_marker_camera_view import test_nki_marker_blocks  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', cases.CASES)
def test_observe(case, tmp_path):
    cases.test_observe(case, 'nki', tmp_path)
