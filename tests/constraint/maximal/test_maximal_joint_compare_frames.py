"""Continuity, object identity and same-entry accuracy for the maximal-joint frame fixture."""

import numpy as np
import pytest

from neuron_sim.constraint.maximal import step_maximal_joint as adapter
from neuron_sim.sim import Sim
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING
from tests.support.cases import maximal_joint_compare_frames
from tests.support.cases.maximal_joint_step_reference import State
from tests.constraint.maximal.test_step_maximal_joint_behaviour import _inputs


def _ratio(actual, target):
    return np.max(abs(actual.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target))))


def _check(actual, expected):
    for name in BINDING.writes:
        value, target = actual[name], expected[name]
        assert value.shape == target.shape
        if name == 'no_response':
            np.testing.assert_array_equal(value, target, strict=True)
        else:
            assert value.dtype == np.float32
            assert _ratio(value, target) <= 1, name
    for slot, rows in enumerate((5, 3, 5, 6)):
        padding = actual['impulse'][:, slot, rows:]
        assert padding.tobytes() == bytes(padding.nbytes)


def test_formal_sequence():
    sim = Sim(maximal_joint_compare_frames.XML, 7, 'reference')
    previous = None
    same_peak = independent_peak = 0.
    for frame in maximal_joint_compare_frames.frames():
        entry = maximal_joint_compare_frames.prepare(sim, frame)
        if previous is None:
            initial = entry
        for name in BINDING.writes:
            source = initial[name] if previous is None else previous[name].copy()
            ids = list(frame.reset)
            source[ids] = initial[name][ids]
            assert entry[name].tobytes() == source.tobytes(), (frame.index, name)
        for name, value in frame.inputs.items():
            if name not in (*State._fields, 'joints'):
                np.testing.assert_array_equal(entry[name], value, strict=True)
        expected = frame.replay(entry)
        sim.step()
        previous = adapter.read_state(sim)
        _check(previous, expected)
        for name in BINDING.writes[:-1]:
            same_peak = max(same_peak, _ratio(previous[name], expected[name]))
            independent_peak = max(independent_peak, _ratio(previous[name], frame.expected[name]))
        for name, fixed in frame.support._asdict().items():
            assert previous[name][:, 0].tobytes() == initial[name][:, 0].tobytes()
            np.testing.assert_array_equal(fixed, initial[name][:, 0])


def test_schedule_and_identity():
    sequence = list(maximal_joint_compare_frames.frames())
    assert [frame.phase for frame in sequence] == [
        'rest', 'load', 'hold', 'reverse', 'release', 'coast', 'reload', 'reset', 'resume']
    _, initial, inputs = _inputs(7)
    first = ((1, 4), (3, 2), (6, 1))
    second = ((1, 2), (2, 3), (5, 4), (6, 3))
    for index, frame in enumerate(sequence):
        assert frame.index == index
        assert frame.reset == ((1, 5) if index == 7 else ())
        assert frame.targets == ((), first, first, first, (), (), second, (), second)[index]
        for joint, original in zip(frame.inputs['joints'], inputs['joints'], strict=True):
            for field in joint._fields:
                np.testing.assert_array_equal(getattr(joint, field), getattr(original, field))
        np.testing.assert_array_equal(frame.inputs['fixed'], np.tile(inputs['fixed'], (7, 1)))
        assert not frame.expected['no_response'].any()
        for name in ('force', 'torque'):
            load = frame.inputs[name]
            assert tuple(zip(*np.nonzero(load.any(axis=-1)), strict=True)) == frame.targets
            if index in (2, 3, 8):
                origin = sequence[6 if index == 8 else 1].inputs[name]
                np.testing.assert_array_equal(load, origin if index == 2 else -origin)
    rest = sequence[0]
    np.testing.assert_array_equal(rest.inputs['xpos'], initial.xpos)
    np.testing.assert_array_equal(rest.inputs['xquat'], initial.xquat)
    for name in ('velocity', 'omega', 'impulse'):
        assert not rest.expected[name].any()


@pytest.mark.parametrize('name', State._fields)
def test_reference_history(name):
    sequence = list(maximal_joint_compare_frames.frames())
    for previous, frame in zip(sequence[:-1], sequence[1:], strict=True):
        expected = previous.expected[name].astype(np.float32)
        ids = list(frame.reset)
        expected[ids] = sequence[0].inputs[name][ids]
        assert frame.inputs[name].tobytes() == expected.tobytes()
        assert frame.expected[name][:, 0].astype(np.float32).tobytes() == sequence[0].inputs[name][:, 0].tobytes()


@pytest.mark.parametrize('env,body', [(1, 4), (3, 2), (6, 1), (2, 3), (5, 4)])
def test_remove_one_load(env, body):
    other = np.arange(7) != env
    alternative = None
    for frame in maximal_joint_compare_frames.frames():
        entry = dict(frame.inputs)
        if alternative is not None:
            for name in State._fields:
                entry[name] = alternative[name].astype(np.float32)
                ids = list(frame.reset)
                entry[name][ids] = frame.inputs[name][ids]
        if (env, body) in frame.targets:
            for name in ('force', 'torque'):
                entry[name] = entry[name].copy()
                entry[name][env, body] = 0
        alternative = frame.replay(entry)
        for name, value in alternative.items():
            assert value[other].tobytes() == frame.expected[name][other].tobytes(), name
            if env in frame.reset:
                assert value[env].tobytes() == frame.expected[name][env].tobytes(), name
        if (env, body) in frame.targets:
            for name in ('velocity', 'omega'):
                assert _ratio(alternative[name][env, body], frame.expected[name][env, body]) > 1
            assert _ratio(alternative['impulse'][env], frame.expected['impulse'][env]) > 1
        if (env, body) == (1, 4) and 1 <= frame.index <= 3:
            changed = (alternative['velocity'][env] != frame.expected['velocity'][env]).any(axis=1)
            np.testing.assert_array_equal(changed, np.arange(5) >= 4 - frame.index)


def test_formal_isolation_until_reset():
    loaded, control = (Sim(maximal_joint_compare_frames.XML, 7, 'reference') for _ in range(2))
    other = np.arange(7) != 1
    for frame in maximal_joint_compare_frames.frames():
        maximal_joint_compare_frames.prepare(loaded, frame)
        entry = maximal_joint_compare_frames.prepare(control, frame)
        if (1, 4) in frame.targets:
            entry['force'][1, 4] = entry['torque'][1, 4] = 0
            adapter.set_inputs(control, force=entry['force'], torque=entry['torque'])
        loaded.step()
        control.step()
        actual, plain = adapter.read_state(loaded), adapter.read_state(control)
        for name in BINDING.writes:
            assert actual[name][other].tobytes() == plain[name][other].tobytes(), name
            if frame.index >= 7:
                assert actual[name][1].tobytes() == plain[name][1].tobytes(), name
        if 1 <= frame.index < 7:
            assert _ratio(actual['velocity'][1], plain['velocity'][1]) > 1


def test_detached_reproducible_frames(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('reference must not consult simulator state or the joint step')

    monkeypatch.setattr(adapter, 'read_state', forbidden)
    monkeypatch.setattr('neuron_sim.constraint.maximal.maximal_joint_step.reference.run', forbidden)
    for left, right in zip(maximal_joint_compare_frames.frames(), maximal_joint_compare_frames.frames(), strict=True):
        for name, value in left.replay(left.inputs).items():
            assert value.tobytes() == left.expected[name].tobytes(), name
        for values, duplicate in ((left.inputs, right.inputs), (left.expected, right.expected)):
            for name, value in values.items():
                if name != 'joints':
                    assert value.tobytes() == duplicate[name].tobytes()
                    value.fill(0)
        assert right.inputs['mass'].all()
        assert right.expected['xquat'].any()
