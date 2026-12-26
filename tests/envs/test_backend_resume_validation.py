"""Backend resume decisions against uninterrupted action consumption."""

from copy import deepcopy

import numpy as np
import pytest

from neuron_sim.io.archive.archive_episode_boundary import EpisodeBoundary
from neuron_sim.envs.backend_resume_validation import validate_backend_resume
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.io.checkpoint.state_archive import restore_state, save_state
from tests.envs.test_decimation_checkpoint_reference import MODEL, ActionCursor


def _checkpoint(tmp_path, periods, cut, resets=None, pending=()):
    periods = np.asarray(periods)
    size = len(periods)
    ids = np.arange(size)
    api = JointBackend(MODEL, size)
    api.sim.write(time=(ids + 1).astype(np.float32))
    boundary = EpisodeBoundary(api.joint_pos)
    generation = np.zeros_like(ids)
    start = np.zeros_like(ids)
    initial = np.zeros_like(ids)
    cursor = ActionCursor(np.zeros_like(ids), np.zeros_like(ids), np.zeros((size, 1), np.float32))
    actions = (ids[:, None] + 1 + np.arange(cut + periods.max()) / 16).astype(np.float32)
    for tick in range(1, cut + 1):
        cursor.take(actions, periods)
        api.set_control(cursor.held)
        api.write_data_to_sim()
        api.step()
        api.refresh()
        selected = (resets or {}).get(tick, [])
        terminated = np.isin(ids, selected)
        truncated = np.isin(ids, pending) & (tick == cut)
        assert boundary.commit(ids, generation, api.joint_pos, terminated, truncated).all()
        if selected:
            api.sim.reset(env_ids=selected)
            api.refresh()
            assert boundary.reset(selected, generation[selected], api.joint_pos[selected]).all()
            start[selected] = tick
            initial[selected] = cursor.consumed[selected]
            generation[selected] += 1
            cursor.remaining[selected] = 0

    api.set_control(-cursor.held)
    save_state(api.sim, tmp_path / 'physics')
    restored = JointBackend(MODEL, size)
    restore_state(restored.sim, tmp_path / 'physics')
    saved = dict(cursor=deepcopy(cursor), episode=boundary.save(), ctrl=restored.sim.read('ctrl')['ctrl'],
                 physical_step=np.full(size, cut), episode_start=start, consumed_at_start=initial,
                 action_env_id=ids, action_generation=generation, saved_period=periods.copy(), period=periods)
    cursor.remaining[list(pending)] = 0
    first = np.full(size, -1)
    first_action = np.empty_like(cursor.held)
    for offset in range(periods.max()):
        sampled = cursor.take(actions, periods)
        new = sampled[first[sampled] < 0]
        first[new] = offset
        first_action[new] = cursor.held[new]
        if (first >= 0).all():
            break
    return saved, first, first_action, actions


def _check_resume(snapshot):
    saved, first, first_action, actions = snapshot
    plan = validate_backend_resume(**saved)
    np.testing.assert_array_equal(plan.sample_in, first, strict=True)
    resumed = deepcopy(saved['cursor'])
    resumed.remaining = plan.sample_in.copy()
    for offset in range(first.max() + 1):
        sampled = resumed.take(actions, saved['saved_period'])
        due = np.flatnonzero(first == offset)
        np.testing.assert_array_equal(sampled[first[sampled] >= offset], due, strict=True)
        np.testing.assert_array_equal(resumed.held[due], first_action[due], strict=True)
    return plan


@pytest.mark.parametrize('periods,cut', [([4], 0), ([4], 1), ([4], 2), ([4], 3), ([4], 4),
                                         ([1] * 7, 5), ([3, 4, 5] * 43, 7)])
def test_uninterrupted(tmp_path, periods, cut):
    plan = _check_resume(_checkpoint(tmp_path, periods, cut))
    np.testing.assert_array_equal(plan.phase, [cut % period for period in periods], strict=True)
    np.testing.assert_array_equal(plan.reinitialize, np.full(len(periods), cut == 0), strict=True)


def test_partial_resets_and_pending_end(tmp_path):
    snapshot = _checkpoint(tmp_path, [4, 4, 3, 5, 4, 4, 3], 6, {2: [5, 1], 5: [5], 6: [3]}, [4])
    saved = snapshot[0]
    plan = _check_resume(snapshot)
    np.testing.assert_array_equal(plan.phase, [2, 0, 0, 0, 0, 1, 0], strict=True)
    np.testing.assert_array_equal(np.flatnonzero(plan.reinitialize), [3, 4])
    np.testing.assert_array_equal(saved['cursor'].remaining, [2, 0, 0, 0, 2, 3, 0])
    assert saved['episode']['current']['pending_reset'][4]


def test_independent_step_origins(tmp_path):
    snapshot = _checkpoint(tmp_path, [4] * 3, 6, {2: [2], 3: [0]})
    saved = snapshot[0]
    saved['period'] = 4
    offsets = np.array([1, 10, 23])
    saved['physical_step'] += offsets
    saved['episode_start'] += offsets
    plan = _check_resume(snapshot)
    np.testing.assert_array_equal(plan.phase, [3, 2, 0], strict=True)
    assert not plan.reinitialize.any()


@pytest.fixture
def checkpoint(tmp_path):
    return _checkpoint(tmp_path, [4, 3, 5], 5, {3: [1]})[0]


@pytest.mark.parametrize('field,value,error', [
    ('period', 5, 'period'), ('saved_period', 5, 'period'), ('period', 0, 'period'),
    ('physical_step', 9, 'physical step'), ('physical_step', 4, 'physical step'),
    ('episode_start', 1, 'physical step'), ('action_generation', 1, 'owner'),
    ('action_env_id', 2, 'owner'), ('consumed_at_start', 1, 'consumption'),
    ('consumed', 1, 'consumption'), ('remaining', 0, 'lifetime'), ('remaining', 4, 'lifetime'),
    ('remaining', -1, 'remaining'), ('held', 9, 'held action'), ('ctrl', -1, 'held action'),
    ('held', np.nan, 'control batch'), ('generation', 1, 'owner'), ('step', 6, 'physical step'),
    ('pending_reset', True, 'boundary state'), ('env_id', 1, 'environment order'),
])
def test_corrupt_row(checkpoint, field, value, error):
    if field in checkpoint:
        target = checkpoint[field]
    elif hasattr(checkpoint['cursor'], field):
        target = getattr(checkpoint['cursor'], field)
    else:
        target = checkpoint['episode']['current'][field]
    target[0] = value
    with pytest.raises(ValueError, match=error):
        validate_backend_resume(**checkpoint)


@pytest.mark.parametrize('field,invalid', [('period', True), ('physical_step', [5., 5., 5.]),
                                           ('episode_start', [0]), ('action_generation', [0, 2**63, 0])])
def test_invalid_metadata(checkpoint, field, invalid):
    checkpoint[field] = invalid
    with pytest.raises(ValueError, match=field):
        validate_backend_resume(**checkpoint)
