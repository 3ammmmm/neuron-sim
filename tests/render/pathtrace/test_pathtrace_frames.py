"""The frame store of the step loop: counting due steps, the first sample counter of each frame, storing a render
result, the temporal history, selecting environments and the checks of its arguments.
"""

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_frames.host import Frames
from neuron_sim.render.pathtrace.pathtrace_scene.static import Denoise, PathTrace

NENV, NCAM, HEIGHT, WIDTH = 3, 2, 4, 5


def _result(value=0., history=False):
    """A render result of every environment: linear, srgb, depth, and a history when asked for."""
    linear = np.full((NENV, NCAM, HEIGHT, WIDTH, 3), value, np.float32)
    linear += np.arange(NENV, dtype=np.float32)[:, None, None, None, None]
    result = {'linear': linear, 'srgb': np.zeros(linear.shape, np.uint8),
              'depth': np.full((NENV, NCAM, HEIGHT, WIDTH), -1., np.float32)}
    if history:
        result['history'] = {'linear': linear.copy(), 'count': np.ones(linear.shape[:-1], np.int32)}
    return result


def test_without_settings_never_due():
    frames = Frames()
    assert frames.settings is None and frames.every == 0
    assert not any(frames.due() for _ in range(5))
    assert frames.count == 5 and frames.frame == 0
    assert frames.latest is None and frames.history is None
    assert not frames.current() and not frames.temporal


def test_every_zero_never_due():
    frames = Frames(PathTrace())
    assert frames.every == 0
    assert [frames.due() for _ in range(4)] == [False] * 4


@pytest.mark.parametrize(('every', 'expected'), [
    (1, [True] * 6),
    (2, [False, True, False, True, False, True]),
    (3, [False, False, True, False, False, True]),
])
def test_due_counts_steps(every, expected):
    frames = Frames(PathTrace(every=every))
    assert frames.every == every
    assert [frames.due() for _ in expected] == expected
    assert frames.count == len(expected)


def test_first_sample_follows_frames():
    frames = Frames(PathTrace(spp=4, every=1))
    starts = []
    for _ in range(3):
        starts.append(frames.first_sample)
        frames.due()
        frames.store(_result(), frames.count)
    assert starts == [0, 4, 8]
    assert frames.frame == 3


def test_first_sample_wraps():
    frames = Frames(PathTrace(spp=8, every=1))
    frames.frame = 2**29 + 1
    assert frames.first_sample == 8


def test_store_keeps_outputs_and_step():
    frames = Frames(PathTrace(every=2))
    frames.due()
    frames.due()
    result = _result(.5)
    stored = frames.store(result, frames.count)
    assert stored is frames.latest
    assert set(stored) == {'linear', 'srgb', 'depth', 'step'}
    assert stored['step'] == 2 and frames.frame == 1
    np.testing.assert_array_equal(stored['linear'], result['linear'])
    assert frames.current()
    frames.due()
    assert not frames.current()


def test_store_keeps_history_only_when_temporal():
    plain = Frames(PathTrace(every=1, denoise=Denoise()))
    plain.store(_result(history=True), 1)
    assert plain.history is None and 'history' not in plain.latest
    temporal = Frames(PathTrace(every=1, denoise=Denoise(temporal=True)))
    assert temporal.temporal
    result = _result(history=True)
    temporal.store(result, 1)
    assert temporal.history is result['history']
    assert 'history' not in temporal.latest


def test_select_environments():
    frames = Frames(PathTrace(every=1))
    frames.due()
    frames.store(_result(), frames.count)
    every = frames.select()
    assert every['step'] == 1
    np.testing.assert_array_equal(every['linear'], frames.latest['linear'])
    assert every['linear'] is not frames.latest['linear']
    pair = frames.select([2, 0])
    for name in ('linear', 'srgb', 'depth'):
        assert pair[name].shape[0] == 2
        np.testing.assert_array_equal(pair[name], frames.latest[name][[2, 0]])
    np.testing.assert_array_equal(pair['linear'][:, 0, 0, 0, 0], [2., 0.])
    # the selection is a copy: changing it leaves the store alone
    pair['linear'][...] = 7.
    assert (frames.latest['linear'] != 7.).all()


def test_select_before_any_frame():
    with pytest.raises(ValueError, match='every=N'):
        Frames().select()
    with pytest.raises(ValueError, match='after step 3'):
        Frames(PathTrace(every=3)).select()


def test_refuses_wrong_values():
    with pytest.raises(TypeError, match='PathTrace'):
        Frames({'every': 2})
    frames = Frames(PathTrace(every=1))
    with pytest.raises(TypeError, match='dict'):
        frames.store([1, 2], 1)
    with pytest.raises(ValueError, match='step'):
        frames.store(_result(), -1)
    with pytest.raises(ValueError, match='step'):
        frames.store(_result(), True)


def test_stale_turns_current_off_until_the_next_frame():
    frames = Frames(PathTrace(every=1))
    frames.due()
    frames.store(_result(.5), frames.count)
    assert frames.current()
    frames.stale()
    assert not frames.current()
    assert frames.select()['step'] == 1
    frames.due()
    frames.store(_result(), frames.count)
    assert frames.current()


def test_stale_restarts_the_history_of_the_given_rows():
    frames = Frames(PathTrace(every=1, denoise=Denoise(temporal=True)))
    result = _result(history=True)
    frames.store(result, 1)
    frames.stale([1])
    assert (frames.history['count'][1] == 0).all()
    assert (frames.history['count'][[0, 2]] == 1).all()
    assert (result['history']['count'] == 1).all()
    frames.stale()
    assert (frames.history['count'] == 0).all()


def test_clone_rows_copies_latest_and_history():
    frames = Frames(PathTrace(every=1, denoise=Denoise(temporal=True)))
    result = _result(history=True)
    frames.due()
    frames.store(result, frames.count)
    frames.clone_rows(np.array([0]), np.array([2]))
    np.testing.assert_array_equal(frames.latest['linear'][2], result['linear'][0])
    np.testing.assert_array_equal(frames.latest['linear'][[0, 1]], result['linear'][[0, 1]])
    np.testing.assert_array_equal(frames.history['linear'][2], result['history']['linear'][0])
    assert frames.latest['step'] == 1 and frames.current()
    # the arrays the render returned are not written in place
    assert result['linear'][2, 0, 0, 0, 0] == 2.
