"""Verify checkpoint fidelity separately from forward reconstruction."""

import numpy as np
import pytest

from neuron_sim.io.checkpoint import checkpoint_step_extension as archive
from neuron_sim.sim import Sim
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from tests.support.cases import archive_sequence
from tests.support import extension_case_runner
from tests.support.mujoco_reference import metrics

TABLE = metrics.Tolerances.load()
CASES = list(archive_sequence.cases('archive_sequence', 1231))
INTEGRATED = ('qpos', 'qvel', 'act', 'time', 'qacc_warmstart')


def _exact(actual, expected):
    for name in STATE_FIELDS:
        got, want = actual[name], expected[name]
        assert got.shape == want.shape and got.dtype == want.dtype, name
        assert got.tobytes() == want.tobytes(), name


def _ratio(actual, expected, segment, names, *, enforce=True):
    maximum = 0.
    for name in names:
        field = 'qacc' if segment == 'forward' and name == 'qacc_warmstart' else name
        dtype = actual[name].dtype
        bounds = TABLE.lookup(segment, field, dtype.name)
        result = metrics.check_array(name, actual[name], expected[name], *bounds, dtype)
        assert result.n and np.isfinite(result.err), result.line()
        if enforce:
            assert result.ok, result.line()
        maximum = max(maximum, result.err / result.tol)
    return maximum


def _compare(frame, expected, enforce):
    np.testing.assert_array_equal(frame.actual['ctrl'], expected['ctrl'])
    forward = (*archive_sequence.DERIVED, 'qacc_warmstart')
    return max(_ratio(frame.actual, expected, 'step', INTEGRATED[:-1], enforce=enforce),
               _ratio(frame.actual, expected, 'forward', forward, enforce=enforce))


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['name'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sequence(case, dtype, tmp_path):
    frames = list(archive_sequence.sequence(case, tmp_path / 'archive', dtype))
    cut = case['cut']
    assert [(frame.phase, frame.tick) for frame in frames] == [
        *(('step', tick) for tick in range(1, cut + 1)), ('restore', cut), ('step', cut + 1), ('step', cut + 2)]
    before, restored, first, second = frames[-4:]
    _exact(restored.actual, before.actual)
    for name in ('act', 'time', 'qacc_warmstart'):
        values = before.actual[name]
        assert values.all() and np.unique(values).size == case['nenv']
    assert np.all(before.actual['act'] != before.actual['ctrl'])
    assert np.any(restored.independent['qacc'] != before.independent['qacc_warmstart'])
    assert np.all(first.actual['ctrl'] != before.actual['ctrl'])
    assert np.all(second.actual['ctrl'] != first.actual['ctrl'])
    if cut > 1:
        active = before.independent['qfrc_constraint'] != 0
        assert active.any() and not active.all()
    independent = replay = 0.
    for frame in frames:
        _exact(frame.actual, frame.continuous)
        for name in ('qfrc_applied', 'xfrc_applied'):
            np.testing.assert_array_equal(frame.actual[name], case['inputs'][name])
        np.testing.assert_array_equal(frame.actual['ctrl'], case['controls'][frame.tick - 1])
        independent = max(independent, _compare(frame, frame.independent, False))
        replay = max(replay, _compare(frame, frame.replay, True))
        if frame.phase == 'step':
            np.testing.assert_array_equal(frame.actual['qacc_warmstart'], frame.actual['qacc'])
            replay = max(replay, _ratio(frame.actual, frame.euler, 'integrate_euler', INTEGRATED))
            replay = max(replay, _ratio(frame.actual, frame.replay, 'actuation', ('act_dot', 'qfrc_actuator')),
                         _ratio(frame.actual, frame.replay, 'acceleration', ('qfrc_smooth', 'qacc_smooth')))


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['name'])
def test_compare_step(case):
    expected, rules = case['reference'](case['inputs'])
    sim = Sim(case['source'], case['nenv'])
    sim.write(**case['inputs'])
    sim.step()
    extension_case_runner.compare(sim.read(*case['outputs']), expected, rules, case['nenv'])


@pytest.mark.parametrize('fault,field', [('act', 'act'), ('time', 'time'), ('qacc_warmstart', 'qacc_warmstart'),
                                         ('shift', 'time'), ('repeat', 'act')])
def test_detect_fault(fault, field, monkeypatch, tmp_path):
    restore = archive.restore_state

    def faulty(sim, path, *, env_ids):
        restore(sim, path, env_ids=np.roll(env_ids, 1) if fault == 'shift' else env_ids)
        if fault == 'repeat':
            monkeypatch.setattr(sim, 'write', lambda **fields: None)
        elif fault == 'qacc_warmstart':
            state = sim.read('time', 'qpos', 'qvel', 'act', 'ctrl', 'qfrc_applied', 'xfrc_applied')
            sim.reset()
            sim.write(**state)
        elif fault != 'shift':
            sim.write(**{fault: np.zeros_like(sim.read(fault)[fault])})

    monkeypatch.setattr(archive, 'restore_state', faulty)
    case = next(item for item in CASES if item['nenv'] == 129 and item['cut'] == 1)
    frames = archive_sequence.sequence(case, tmp_path / 'archive')
    frame = next(item for item in frames if item.phase == 'restore')
    if fault == 'repeat':
        frame = next(frames)
    with pytest.raises(AssertionError, match=field):
        _exact(frame.actual, frame.continuous)
