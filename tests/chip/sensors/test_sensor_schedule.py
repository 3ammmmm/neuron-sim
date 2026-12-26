"""Live resident reset trajectories and fault sensitivity."""

import numpy as np
import pytest

from tests.support.cases import sensor_schedule_capability as schedule
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def live():
    return {level: schedule.reset_run(19) for level in ('3', '4')}


def check_frames(frames):
    assert len(frames) == schedule.FRAMES
    for frame in frames:
        gate.check_step(frame, schedule.NENV, schedule.SEGMENTS)
        assert frame['accounting']['host_copies'] == frame['accounting']['host_segments'] == 0
        steps = [step for step in frame['plan']['steps'] if step['segment'] in schedule.SEGMENTS]
        assert [step['segment'] for step in steps] == schedule.SEGMENTS
        for step in steps:
            assert [event['nenv'] for event in step['launches']] == [128, 1]
        for check in frame['checks'].values():
            assert check['kind'] == 'exact' and check['mismatches'] == 0
            assert check['actual_sha256'] == check['reference_sha256']


def check_reset(report):
    frames = report['frames']
    check_frames(frames)
    assert report['initial'] == report['restored'] == frames[0]['entry_sha256']
    reset = report['reset']
    assert reset['frame'] == schedule.RESET and reset['ids'] == schedule.IDS
    assert reset['before'] == frames[schedule.RESET - 1]['exit_sha256']
    assert reset['after'] == frames[schedule.RESET]['entry_sha256']
    assert reset['checks'].keys() == reset['after'].keys()
    for name, check in reset['checks'].items():
        assert check['actual_sha256'] == check['reference_sha256'] == reset['after'][name]
    for index, frame in enumerate(frames):
        if index not in (0, schedule.RESET):
            assert frame['entry_sha256'] == frames[index - 1]['exit_sha256']
        for name, check in frame['checks'].items():
            assert check['actual_sha256'] == frame['exit_sha256'][name]


def test_live_reset(live):
    for report, observations in live.values():
        check_reset(report)
        for tick, state in enumerate(observations):
            now = np.full(schedule.NENV, tick)
            if tick >= schedule.RESET:
                now[schedule.IDS] -= schedule.RESET
            np.testing.assert_array_equal(state['sensor_clock'][:, 0], now + 1)
            np.testing.assert_array_equal(state['sensor_valid'][:, 1], now >= 2)
            np.testing.assert_array_equal(state['sensor_source_step'][:, 1, 0], np.maximum(-1, now - 2))
            np.testing.assert_array_equal(state['sensor_source_step'][:, 2, 0], now - now % 3)
            np.testing.assert_array_equal(state['sensordata'][:, 0], state['sensor_raw'][:, 0])
            np.testing.assert_array_equal(state['sensor_queued_step'][np.arange(len(now)), 1, now % 3, 0], now)
    for left, right in zip(live['3'][0]['frames'], live['4'][0]['frames'], strict=True):
        assert left['exit_sha256'] == right['exit_sha256']


@pytest.mark.parametrize('fault,field', [('offset', 'sensor_queue'), ('restart', 'sensor_clock'),
                                         ('pollution', 'sensordata'), ('late', 'sensordata'),
                                         ('stale', 'sensor_source_step'), ('valid', 'sensor_valid')])
def test_reject_corruption(live, fault, field):
    observations = live['3'][1]
    tick = schedule.RESET + 1
    start = np.zeros(schedule.NENV, int)
    start[schedule.IDS] = schedule.RESET
    trace = np.stack([state['sensor_raw'] for state in observations[:tick + 1]])
    want = schedule.expected(trace, start)
    damaged = {name: value.copy() for name, value in observations[tick].items()}
    value = damaged[field]
    if fault == 'offset':
        value[:] = np.roll(value, 1, axis=2)
    elif fault == 'restart':
        value[:] = observations[0][field]
    elif fault == 'pollution':
        value[127, 1] = value[128, 1]
    elif fault == 'late':
        value[:, 0] = trace[-2, :, 0]
    elif fault == 'stale':
        value[schedule.IDS, 1] = observations[schedule.RESET - 1][field][schedule.IDS, 1]
    else:
        value[schedule.IDS, 1] = 1
    with pytest.raises(ValueError, match=f'{field}: bit mismatch'):
        gate.compare(damaged, want, schedule.exact(want), schedule.NENV)
