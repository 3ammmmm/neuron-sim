"""Stable event identities across real sleep checkpoints and failed commits."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_wake_receipt import WakeEvent, WakeReceipt, prepare_wake
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from tests.support.cases.sleep_checkpoint_reference import _advance, _restart, _scene
from tests.solver.sleep.test_sleep_step import batch


def _sleeping(nenv, dtype):
    record = _scene(nenv, dtype)
    for step in range(1, 5):
        record, _ = _advance(record, step)
    assert record.sleeping.all()
    return record


def _input(record):
    model, data = batch(record.xpos.dtype, len(record.env_id), 5, 4)
    edges = (record.edges[..., None] == record.body_id[:, None, None, :]).argmax(axis=-1)
    return model, data.replace(**record.state._asdict(), quiet_time=record.quiet_time,
                               edges=edges.astype(np.int32), valid=record.valid)


def _save(record, frame):
    return record._replace(**{name: getattr(frame, name) for name in (*record.state._fields, 'quiet_time')})


def _stage(record, data, step, events=(), receipt=None):
    return prepare_wake(data, record.env_id, record.body_id, np.full(data.nenv, step), events, receipt=receipt)


def _run(model, data, plan):
    return sleep_step.run(model, data.replace(wake_request=data.wake_request | plan.wake_request))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('cut', [4, 5, 6])
def test_checkpoint_replay(dtype, nenv, cut):
    reference = branch = _sleeping(nenv, dtype)
    early = [WakeEvent(env, 11, 5, source) for env in branch.env_id for source in (7, 8)]
    later = [WakeEvent(env, 23, 6, 7) for env in branch.env_id[::2]]
    new = [WakeEvent(env, 37, 9, 7) for env in branch.env_id]
    receipt = WakeReceipt(pending=frozenset(early + later))
    for step in range(5, 11):
        if step == cut + 1:
            branch = _restart(branch)
        model, direct = _input(reference)
        direct.wake_request[:, 0] = step == 5
        direct.wake_request[::2, 1] = step == 6
        direct.wake_request[:, 2] = step == 9
        expected = sleep_step.run(model, direct)
        _, data = _input(branch)
        incoming = early * 2 if step > 5 else []
        if step >= 9:
            incoming += new
        plan = _stage(branch, data, step, incoming, receipt)
        order = np.argsort(branch.env_id)
        index = (order[:, None], np.argsort(branch.body_id[order], axis=1))
        equal(plan.wake_request[index], direct.wake_request)
        assert plan.receipt.consumed == receipt.consumed
        actual = _run(model, data, plan)
        receipt = plan.finish(actual, completed=np.ones(nenv, bool))
        assert receipt.consumed == {event for event in early + later + new if event.step <= step}
        assert receipt.pending == (set(later) if step == 5 else set())
        first = np.zeros_like(direct.sleeping)
        first[:, ::2] = step in (5, 9)
        first[::2, 1::2] = step == 6
        equal(actual.first_awake[index], first)
        equal(actual.wake[index], first)
        for name in (*branch.state._fields, 'quiet_time', 'active', 'solver_seed'):
            equal(getattr(actual, name)[index], getattr(expected, name), strict=True, err_msg=name)
        reference, branch = _save(reference, expected), _save(branch, actual)


def test_partial_reset_cancels_only_through_committed_step():
    record = _restart(_sleeping(3, np.float32))
    model, data = _input(record)
    data.reset[:] = [True, False, True]
    old = [WakeEvent(env, 11, 5, 0) for env in record.env_id]
    future = WakeEvent(record.env_id[0], 11, 6, 0)
    plan = _stage(record, data, 5, [*old, future])
    equal(plan.wake_request, (record.body_id == 11) & ~data.reset[:, None])
    result = _run(model, data, plan)
    equal(result.first_awake, np.isin(record.body_id, [11, 37, 59]) & ~data.reset[:, None])
    receipt = plan.finish(result, completed=[True, True, False])
    assert receipt.pending == {old[2], future}
    assert receipt.consumed == {old[1]}
    assert receipt.reset_through == {(record.env_id[0], 5)}
    retry = _stage(record, data, 5, old, receipt)
    assert not retry.wake_request.any()
    receipt = retry.finish(_run(model, data, retry), completed=[False, False, True])
    assert receipt.pending == {future}
    next_plan = _stage(record, result, 6, old, receipt)
    equal(next_plan.wake_request, (record.body_id == 11) & (np.arange(3)[:, None] == 0))
    awake = _run(model, result, next_plan)
    assert not awake.first_awake.any()
    assert next_plan.finish(awake, completed=[True] * 3).consumed == {old[1], future}


@pytest.mark.parametrize('fault', ['old_bad', 'new_bad', 'rollback'])
def test_failed_row_retries_without_reissuing_success(fault):
    record = _sleeping(2, np.float64)
    model, data = _input(record)
    events = [WakeEvent(env, 11, 5, 0) for env in record.env_id]
    if fault == 'old_bad':
        data.flags[0] = 1 << bit('BAD_STATE')
    if fault == 'new_bad':
        data = data.replace(quiet_time=data.quiet_time.copy())
        data.quiet_time[0, 0] = -1
    plan = _stage(record, data, 5, events)
    assert plan.receipt.pending == set(events) and not plan.receipt.consumed
    assert bool(plan.wake_request[0, 0]) == (fault != 'old_bad')
    result = _run(model, data, plan)
    receipt = plan.finish(result, completed=[fault != 'rollback', True])
    assert receipt.pending == {events[0]} and receipt.consumed == {events[1]}
    _, clean = _input(record)
    retry = _stage(record, clean, 5, events[1:], receipt)
    equal(np.argwhere(retry.wake_request), [[0, 0]])
    done = retry.finish(_run(model, clean, retry), completed=[True, True])
    assert done.consumed == set(events) and not done.pending
    assert not _stage(record, clean, 8, events, done).wake_request.any()


def test_same_source_across_components_and_rewired_body():
    record = _sleeping(1, np.float32)
    model, data = _input(record)
    data = data.replace(valid=np.array([[True, True, False, False]]))
    data.body_island.fill(0)
    left, right = [WakeEvent(101, body, 5, 1) for body in (11, 23)]
    plan = _stage(record, data, 5, [left, right, right])
    equal(plan.wake_request, [[True, True, False, False, False]])
    result = _run(model, data, plan)
    equal(result.first_awake, [[True, True, True, True, False]])
    assert plan.finish(result, completed=[True]).consumed == {left, right}


def test_independent_clocks_and_absent_environment():
    record = _sleeping(2, np.float32)
    model, data = _input(record)
    due, future, absent = [WakeEvent(env, 23, 5, 1) for env in (101, 108, 115)]
    plan = prepare_wake(data, record.env_id, record.body_id, [7, 4], [due, future, absent])
    equal(np.argwhere(plan.wake_request), [[0, 1]])
    result = _run(model, data, plan)
    receipt = plan.finish(result, completed=[True, True])
    assert receipt.pending == {future, absent} and receipt.consumed == {due}
    resumed = _sleeping(3, np.float32)
    _, data = _input(resumed)
    equal(np.argwhere(_stage(resumed, data, 8, receipt=receipt).wake_request), [[1, 1], [2, 1]])


@pytest.mark.parametrize('field', ['wake_request', 'wake', 'active'])
def test_missing_commit_acknowledgement(field):
    record = _sleeping(1, np.float32)
    model, data = _input(record)
    event = WakeEvent(101, 11, 5, 1)
    plan = _stage(record, data, 5, [event])
    result = _run(model, data, plan)
    getattr(result, field)[0, 0] = field == 'wake_request'
    assert plan.finish(result, completed=[True]) == WakeReceipt(pending={event})


@pytest.mark.parametrize('fault', ['env', 'body', 'source', 'step', 'fixed', 'unknown'])
def test_invalid_identity(fault):
    record = _sleeping(2, np.float32)
    _, data = _input(record)
    if fault == 'env':
        record = record._replace(env_id=np.array([101, 101]))
    if fault == 'body':
        record = record._replace(body_id=np.zeros_like(record.body_id))
    if fault == 'fixed':
        data.fixed[0, 0] = True
    event = WakeEvent(101, 99 if fault == 'unknown' else 11, 5, -1 if fault == 'source' else 0)
    with pytest.raises(ValueError):
        _stage(record, data, 5.0 if fault == 'step' else 5, [event])
