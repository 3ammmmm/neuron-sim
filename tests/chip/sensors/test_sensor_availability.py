"""sensor_availability on a NeuronCore: the simulator frames, each launch on the device, bit for bit."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models import test_sensor_availability as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case,nenv,frames', [
    ('cycle', 1, 6), ('all', 7, 4), ('random', 7, 4), ('reset', 7, 4),
    ('bad', 7, 2), ('equal', 7, 2), ('wide', 7, 2), ('tail', 129, 2),
])
def test_frames(case, nenv, frames, tmp_path, monkeypatch):
    monkeypatch.setattr(cases, '_frame', lambda kernel, data, folder: kernel.simulate(data))
    cases.test_frames(case, nenv, frames, 'nki', tmp_path)
