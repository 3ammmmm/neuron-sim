"""depth_point_view on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_depth_point_view as cases
from tests.sensors.models.test_depth_point_view import test_nki_dynamic_reuse  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', cases.CASES)
def test_view(case, tmp_path):
    cases.test_view('nki', case, tmp_path)
