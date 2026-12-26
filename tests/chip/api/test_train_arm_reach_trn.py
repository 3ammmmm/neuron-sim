"""Independent scoring and negative controls for arm-reach training."""

from copy import deepcopy

import numpy as np
import pytest

from tools.chip_runs.envs import train_arm_reach as reach

pytestmark = pytest.mark.chip


def check_record(record):
    assert record['device'] == 'trn' and record['batch'] == reach.BATCH
    assert record['path_source'] in ('reported', 'reconstructed')
    count = record['launches_per_step']
    assert count == len(record['kernels'])
    if record['path'] == 'step':
        assert record['fallback_reason'] is None and record['kernels'] == ['fused_step']
    else:
        assert record['path'] in ('segments', 'groups')
        if record['path_source'] == 'reported':
            assert record['fallback_reason']
        if record['path'] == 'segments':
            assert record['kernels'] == record['formal_segments']
        assert count > 1 and 'fused_step' not in record['kernels']
    assert len(record['curve']) == reach.ROUNDS
    episodes = [record['before'], *record['curve'], record['after']]
    assert record['launches'] == sum(stats['launches'] for stats in episodes)
    assert record['execute_seconds'] == sum(stats['execute_seconds'] for stats in episodes)
    assert record['wall_seconds'] >= sum(stats['wall_seconds'] for stats in episodes)
    for stats in episodes:
        assert stats['launches'] == reach.HORIZON * count
        assert 0 < stats['execute_seconds'] < stats['wall_seconds']
        event = stats['last_launch']
        assert event['kernel'] == record['kernels'][-1] and event['executed'] == 'chip' and event['nenv'] == reach.BATCH
        assert 0 < event['sbuf_allocated'] <= 212984
        assert 0 < event['sbuf_peak'] <= 212984 and sum(event['instructions'].values()) > 0
        step = stats['last_step']
        assert step['calls'] == step['instruction_calls'] == count
        assert 0 < step['execute_seconds'] <= step['seconds'] <= step['wall_seconds'] <= stats['wall_seconds']
        assert event['sbuf_peak'] <= step['sbuf_peak'] <= 212984
        assert all(step['instructions'][engine] >= value for engine, value in event['instructions'].items())
    goals = np.asarray(record['eval_goals'])
    assert np.unique(goals, axis=0).shape == (reach.BATCH, 3)
    assert np.all((np.linalg.norm(goals, axis=1) >= 0.05) & (np.linalg.norm(goals, axis=1) <= 0.75))
    before, after = record['before'], record['after']
    assert record['initial_weights'] != record['trained_weights']
    assert after['mean_distance'] < 0.7 * before['mean_distance']
    assert after['mean_return'] > 0.8 * before['mean_return']
    assert after['success_rate'] > before['success_rate']
    for evaluation in (before, after):
        distance = np.linalg.norm(np.asarray(evaluation['final_tips']) - goals, axis=1)
        np.testing.assert_array_equal(evaluation['success'], distance <= reach.RADIUS)
        np.testing.assert_array_equal(evaluation['distances'], distance)
        assert evaluation['mean_distance'] == distance.mean()
        assert evaluation['success_rate'] == np.mean(distance <= reach.RADIUS)
        assert evaluation['mean_return'] == np.mean(evaluation['returns'])
        example = evaluation['example']
        row = example['row']
        tips = np.asarray(example['tips'])
        assert tips.shape == (reach.HORIZON, 3)
        np.testing.assert_array_equal(tips[-1], evaluation['final_tips'][row])
        assert -np.linalg.norm(tips - goals[row], axis=1).sum() == pytest.approx(evaluation['returns'][row])
        shoulder, elbow = record['eval_qpos'][row]
        expected = 0.4 * np.exp(1j * shoulder) + 0.35 * np.exp(1j * (shoulder + elbow))
        reference = np.array([expected.real, expected.imag, 0])
        ratio = abs(tips[0] - reference) / (16 * np.finfo(np.float32).eps * (abs(reference) + 1))
        assert ratio.max() <= 1
    assert np.linalg.norm(tips[0] - goals[row]) > reach.RADIUS >= distance[row]


@pytest.fixture(scope='module')
def live_training():
    rollout = reach.Reach.rollout
    verify = reach.verify_step
    verified = []
    evaluations = []
    timings = []

    def check_launches(schedule, run, report, durations):
        route = verify(schedule, run, report, durations)
        if not verified:
            verified.append((schedule, run, report, durations))
        timings.extend(durations)
        return route

    def observe(arm, tasks, weights, *, details=False):
        timings.clear()
        returns, stats = rollout(arm, tasks, weights, details=details)
        assert stats['launches'] == len(timings)
        assert stats['execute_seconds'] == sum(timings)
        if details:
            evaluations.append((*tasks, weights.copy(), returns))
        else:
            assert not set(map(tuple, tasks[1])).intersection(map(tuple, evaluations[0][1]))
        return returns, stats

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reach, 'verify_step', check_launches)
        patch.setattr(reach.Reach, 'rollout', observe)
        record = reach.train(0)
        with pytest.raises(ValueError, match='frozen policy'):
            reach.train(0, freeze=True)
    return record, evaluations, verified[0]


def test_live_training_and_frozen_control(live_training):
    record, evaluations, _ = live_training
    check_record(record)
    before, after, frozen_before, frozen_after = evaluations
    for start, goals, _, _ in evaluations:
        np.testing.assert_array_equal(start, before[0])
        np.testing.assert_array_equal(goals, before[1])
    assert not np.array_equal(before[2], after[2])
    for frozen in (frozen_before, frozen_after):
        np.testing.assert_array_equal(frozen[2], before[2])
        np.testing.assert_array_equal(frozen[3], before[3])


@pytest.fixture
def verified_step(live_training):
    schedule, run, report, durations = live_training[2]
    return schedule, deepcopy(run), deepcopy(report), durations.copy()


def test_reconstruct_without_route(verified_step, live_training):
    schedule, run, report, durations = verified_step
    run.pop('path', None)
    run.pop('fallback_reason', None)
    route = reach.verify_step(schedule, run, report, durations)
    assert route['path_source'] == 'reconstructed' and route['fallback_reason'] is None
    assert route['path'] == live_training[0]['path']
    assert route['kernels'] == [launch['kernel'] for launch in report['launches']]


def test_missing_launch_record(verified_step):
    schedule, run, report, durations = verified_step
    run.pop('path', None)
    run['steps'][0].pop('launches')
    with pytest.raises(ValueError, match='missing launch record'):
        reach.verify_step(schedule, run, report, durations)


def test_missing_execute_time(verified_step):
    schedule, run, report, durations = verified_step
    run.pop('path', None)
    with pytest.raises(ValueError, match='execute count mismatch'):
        reach.verify_step(schedule, run, report, durations[:-1])


def test_contradictory_path(verified_step):
    schedule, run, report, durations = verified_step
    run['path'] = 'segments' if len(durations) == 1 else 'step'
    with pytest.raises(ValueError, match='reported path contradicts launches'):
        reach.verify_step(schedule, run, report, durations)


def test_invalid_reason(verified_step):
    schedule, run, report, durations = verified_step
    run['fallback_reason'] = ''
    with pytest.raises(ValueError, match='fallback reason'):
        reach.verify_step(schedule, run, report, durations)


def test_incomplete_accounting(verified_step):
    schedule, run, report, durations = verified_step
    run.pop('path', None)
    report['totals']['seconds'] = 0
    with pytest.raises(ValueError, match='invalid chip accounting'):
        reach.verify_step(schedule, run, report, durations)


def test_wrong_formal_order(verified_step):
    schedule, run, report, durations = verified_step
    run.pop('path', None)
    run['steps'].reverse()
    report['launches'].reverse()
    durations.reverse()
    if len(durations) == 1:
        run['steps'][0]['segment'] = run['steps'][0]['launches'][0]['kernel'] = 'unknown'
        report['launches'][0]['kernel'] = report['launches'][0]['segment'] = 'unknown'
        report['segments']['unknown'] = report['segments'].pop('fused_step')
    with pytest.raises(ValueError, match='formal plan path'):
        reach.verify_step(schedule, run, report, durations)


def test_reach_boundary_and_row_returns():
    tips = np.array([[[0.3, 0.4, 0], [0, 0, 0]], [[0.03, 0, 0], [0, 0, 0.031]]])
    rewards = np.array([[-0.5, 0], [-0.03, -0.031]], np.float32)
    returns, distance = reach.audit(tips, np.zeros((2, 3)), rewards, [True, False])
    np.testing.assert_array_equal(returns, [-0.53, -0.031])
    np.testing.assert_array_equal(distance, [0.03, 0.031])


def test_mismatched_goals():
    goals = np.array([[0.2, 0.4, 0], [0.5, 0.1, 0]])
    with pytest.raises(ValueError, match='goal mismatch'):
        reach.audit(goals[None], goals[::-1], np.zeros((1, 2)), [True, True])


def test_forged_success():
    with pytest.raises(ValueError, match='false success'):
        reach.audit(np.zeros((1, 2, 3)), np.array([[0, 0, 0], [0, 0.5, 0]]), [[0, -0.5]], [True, True])
