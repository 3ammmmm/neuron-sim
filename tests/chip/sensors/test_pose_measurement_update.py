"""pose_measurement_update on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_pose_measurement_update as cases
from tests.sensors.models.test_pose_measurement_update import test_nki_detects_bad_commit  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', ['single', 'antipodal', 'stale', 'missing', 'rollback', 'tail', 'feedback', 'sign',
                                  'translation', 'rotation', 'defaults', 'joint'])
def test_update(case, tmp_path_factory):
    cases.test_update(case, 'nki', {}, tmp_path_factory)
