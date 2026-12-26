"""Public Sim archive forks across a loaded strip's seam failure and fan split."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state as state
from tests.support.cases import cloth_restart as restart
from tests.support.cases import cloth_cycle_reference as strip

pytestmark = pytest.mark.simulator


def _reference(frame):
    count = frame['count'][0]
    return strip.Strip(*(frame[name][:, :count].astype(float) for name in ('position', 'velocity', 'mass')),
                       frame['fixed'][:, :count].copy(), frame['rest_angle'].astype(float),
                       frame['seam_damage'].astype(float))


def _check_against_reference(before, actual, tick, control, trajectory=None):
    ref = _reference(before) if trajectory is None else trajectory
    result = strip.strip_frame(ref, np.ones(4, bool), True)
    assert result['thresholds'] == 0
    split = not control and tick >= 3
    if split and tick == 3:
        ref.split()
    count = 8 if split else 6
    worst = 0.
    for name, target in [('position', ref.position), ('velocity', ref.velocity), ('rest_angle', ref.rest),
                         ('seam_damage', ref.damage)]:
        value = actual[name][:, :target.shape[1]]
        assert value.dtype == np.float32
        ratio = abs(value.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        if trajectory is None:
            assert ratio.max() <= 1, (name, tick, ratio.max())
        worst = max(worst, ratio.max())
    if trajectory is not None:
        return worst
    equal(actual['count'], count)
    equal(actual['mass'][:, :count], ref.mass)
    equal(actual['fixed'][:, :count], ref.fixed)
    equal(actual['position'][:, :count][ref.fixed], ref.position[ref.fixed])
    equal(actual['velocity'][:, :count][ref.fixed], 0.)
    equal(actual['seam_active'], ref.damage < 1)
    equal(actual['seam_active'][:, 0], not split)
    equal(actual['seam_active'][:, 1], True)
    assert np.all(actual['seam_damage'][:, 1] > before['seam_damage'][:, 1])
    equal(actual['time'], tick * strip.DT)
    equal(actual['qvel'], before['qvel'])
    equal(actual['qpos'], tick * strip.DT * actual['qvel'])
    for name in ('env_id', 'face_id', 'hinge_id', 'seam_id', 'plastic_stretch', 'previous', 'direction',
                 'reversal', 'damage'):
        equal(actual[name], before[name], err_msg=name)
    if tick == 3 and split:
        equal(actual['node_id'][:, 6:], np.broadcast_to([[2, 2], [3, 2]], actual['node_id'][:, 6:].shape))
        equal(actual['boundary'][:, [1, 2], [2, 0]], True)
        expected = {'faces': [[0, 1, 2], [2, 1, 3], [6, 7, 4], [4, 7, 5]],
                    'hinges': [[1, 2, 0, 3], [0, 0, 0, 0], [7, 4, 6, 5]], 'active': [True, False, True],
                    'seam_edges': [[[1, 3], [5, 4]], [[3, 2], [6, 7]]]}
    else:
        expected = dict(faces=result['faces'], hinges=result['hinges'], active=result['live'],
                        seam_edges=result['edges'])
        for name in ('node_id', 'boundary'):
            equal(actual[name], before[name])
    for name, values in expected.items():
        equal(actual[name], np.broadcast_to(values, actual[name].shape), err_msg=name)
    return worst


@pytest.fixture(scope='module', params=[False, True], ids=['split', 'control'])
def run(request, tmp_path_factory):
    case = restart.restart_cases(seed=2961)[int(request.param)]
    folder = tmp_path_factory.mktemp('cloth')
    sim = case.start()
    frames = [restart.snapshot(sim)]
    independent = _reference(frames[0])
    replay = trajectory = 0.
    for operation, name, tick in restart.schedule():
        if operation == 'save':
            case.save(sim, folder / name)
            restart.check_frame(restart.snapshot(sim), frames[tick], tick, case.ids)
        elif name == 'main':
            sim = case.advance(sim)
            frames.append(restart.snapshot(sim))
            replay = max(replay, _check_against_reference(frames[-2], frames[-1], tick, case.control))
            trajectory = max(trajectory, _check_against_reference(frames[-2], frames[-1], tick, case.control, independent))
    return case, folder, frames


@pytest.mark.parametrize('branch,cut', [('before', 2), ('after', 3), ('loaded', 4)])
def test_resume_every_commit(run, branch, cut):
    case, folder, frames = run
    target = replace(case, ids=case.ids[::-1])
    operations = [(op, tick) for op, name, tick in restart.schedule() if name == branch]
    assert operations == [('save', cut), ('restore', cut), *(('step', tick) for tick in range(cut + 1, 7))]
    sim = target.restore(folder / branch)
    before = restart.snapshot(sim)
    restart.check_frame(before, frames[cut], cut, target.ids)
    for _, tick in operations[2:]:
        sim = target.advance(sim)
        actual = restart.snapshot(sim)
        restart.check_frame(actual, frames[tick], tick, target.ids)
        _check_against_reference(before, actual, tick, case.control)
        before = actual


def test_same_archive_independent_branches(run):
    case, folder, frames = run
    path = folder / 'after'
    original = path.read_bytes()
    first, second = case.restore(path), case.restore(path)
    left, right = restart.snapshot(first), restart.snapshot(second)
    assert set(restart.TOPOLOGY + restart.SEAMS + state.MOTION + state.HISTORY) == set(state.STATE)
    for name in restart.FIELDS:
        assert not np.shares_memory(left[name], right[name])
        left[name].fill(0)
    restart.check_frame(right, frames[3], 3, case.ids)
    first.write(qvel=np.zeros_like(right['qvel']))
    first = case.advance(first)
    equal(restart.snapshot(first)['qvel'], 0.)
    restart.check_frame(restart.snapshot(second), frames[3], 3, case.ids)
    restart.check_frame(restart.snapshot(case.advance(second)), frames[4], 4, case.ids)
    assert path.read_bytes() == original


@pytest.mark.parametrize('field', ['seam_edges', 'seam_active', 'faces', 'node_id', 'rest_angle', 'seam_damage',
                                   'previous', 'velocity', 'time'])
def test_reject_bad_restore(run, field):
    case, _, frames = run
    broken = {key: value.copy() for key, value in frames[3].items()}
    if field in ('faces', 'node_id'):
        broken[field][-1] = frames[2][field][-1] if not case.control else 0
    elif field in ('seam_edges', 'seam_active'):
        broken[field][-1, 0] = broken[field][-1, 1] if field == 'seam_edges' else not broken[field][-1, 0]
    elif field == 'time':
        broken[field][-1] += strip.DT
    else:
        broken[field][-1] = 0
    with pytest.raises(AssertionError, match=field):
        restart.check_frame(broken, frames[3], 3, case.ids)


def test_reject_double_step_across_cut(run):
    case, _, frames = run
    for tick in (2, 3, 4):
        with pytest.raises(AssertionError, match='time'):
            restart.check_frame(frames[tick + 1], frames[tick], tick, case.ids)


def test_tail_to_single_environment(tmp_path):
    case, _ = restart.restart_cases(seed=1179, nenv=129)
    sim = case.start()
    for _ in range(3):
        sim = case.advance(sim)
    path = tmp_path / 'tail'
    case.save(sim, path)
    single = replace(case, ids=case.ids[-1:])
    branch = single.restore(path)
    restart.check_frame(restart.snapshot(branch), restart.snapshot(sim), 3, single.ids)
    restart.check_frame(restart.snapshot(single.advance(branch)), restart.snapshot(case.advance(sim)), 4, single.ids)
