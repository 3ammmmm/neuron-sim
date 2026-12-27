"""group_observation_stats on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_group_observation_stats as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv,groups,channels,case,clip', [
    (1, 1, 1, 'first', None), (7, 4, 3, 'freeze', 1.5), (129, 4, 3, 'cross', None), (129, 5, 4, 'missing', None),
    (7, 4, 2, 'clear', 2.0), (129, 3, 2, 'constant', None), (257, 3, 2, 'rows', 0.0), (7, 3, 2, 'large', None),
    (41, 1, 2, 'constant', None)])
def test_stream(tmp_path, nenv, groups, channels, case, clip):
    cases.test_stream('nki', tmp_path, nenv, groups, channels, case, clip)


def test_wrong_group_count(tmp_path, monkeypatch):
    cases.test_wrong_group_count('nki', tmp_path, monkeypatch)
