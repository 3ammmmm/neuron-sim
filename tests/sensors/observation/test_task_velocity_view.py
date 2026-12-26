"""Independent DoF sums and analytic task motions.

Replay changing task IDs and DoF memberships on one program per shape.
"""

import numpy as np
import pytest

from neuron_sim.sensors.observation.task_velocity_view.reference import TaskVelocityView, task_velocity_view
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float64, np.float32], ids=['float64', 'float32'])
def dtype(request):
    return request.param


def _check_sums(result, jacp, jacr, qvel, task_ids, masks, active, previous):
    peak = 0.0
    np.testing.assert_array_equal(result.bad, np.zeros(len(active), bool), strict=True)
    for actual, old in zip(result[:3], previous[:3], strict=True):
        assert actual.shape == old.shape and actual.dtype == qvel.dtype
        assert not np.shares_memory(actual, old)
        assert actual[~active].tobytes() == old[~active].tobytes()
    for env in np.flatnonzero(active):
        mask = masks if masks.ndim == 2 else masks[env]
        expected = np.zeros((len(mask) + 2, 6))
        magnitude = np.zeros_like(expected)
        for dof, speed in enumerate(qvel[env]):
            members = [group for group, flags in enumerate(mask) if flags[dof]]
            destinations = [-2, *members] if members else [-2, -1]
            for axis in range(6):
                jac = jacp if axis < 3 else jacr
                term = float(jac[env, task_ids[env], dof, axis % 3]) * float(speed)
                for dest in destinations:
                    expected[dest, axis] += term
                    magnitude[dest, axis] += abs(term)
        actual = np.vstack((result.groups[env], result.total[env], result.remainder[env]))
        if qvel.dtype == np.float64:
            np.testing.assert_array_equal(actual, expected)
        else:
            bound = 16 * np.finfo(np.float32).eps * (magnitude + 1)
            ratio = abs(actual - expected) / bound
            assert np.all(ratio <= 1), (env, ratio.max())
            peak = max(peak, ratio.max())
            np.testing.assert_array_equal(actual[magnitude == 0], 0)


@pytest.mark.parametrize('nenv,ngroup,nv', [(0, 2, 4), (1, 0, 7), (7, 3, 0), (129, 5, 23)])
@pytest.mark.parametrize('shared', [False, True])
def test_shuffled_updates(dtype, nenv, ngroup, nv, shared):
    rng = np.random.default_rng(48)
    jacp, jacr = rng.normal(size=(2, nenv, 4, nv, 3)).astype(dtype)
    qvel = rng.normal(size=(nenv, nv * 2)).astype(dtype)[:, ::2]
    masks = rng.random((nenv, ngroup, nv) if not shared else (ngroup, nv)) < 0.3
    if ngroup:
        masks[..., 0, :] = False
    ids = rng.integers(4, size=nenv, dtype=np.int32)
    active = rng.random(nenv) > 0.25
    active[-1:] = True
    previous = TaskVelocityView(rng.normal(size=(nenv, ngroup, 6)).astype(dtype),
                                rng.normal(size=(nenv, 6)).astype(dtype),
                                rng.normal(size=(nenv, 6)).astype(dtype), np.ones(nenv, bool))
    for order in (np.arange(nenv), rng.permutation(nenv)):
        args = (jacp[order], jacr[order], qvel[order], ids[order], masks if shared else masks[order])
        old = TaskVelocityView(*(field[order] for field in previous))
        enabled = active[order]
        for array in (*args, *old, enabled):
            array.flags.writeable = False
        result = task_velocity_view(*args, active=enabled, previous=old)
        _check_sums(result, *args, enabled, old)
        previous = TaskVelocityView(*(field[np.argsort(order)] for field in result))
        ids = (ids + 1) % 4
        active = ~active


def test_rotation_and_translation(dtype):
    jacp = np.zeros((2, 2, 2, 3), dtype)
    jacr = np.zeros_like(jacp)
    jacr[:, 1, 0] = [0, 0, 1]
    jacp[:, 1, 0] = [-3, 2, 0]
    jacp[:, 0, 1] = [0, 1, 0]
    qvel = np.array([[2, 9], [7, -4]], dtype)
    view = task_velocity_view(jacp, jacr, qvel, [1, 0], [[True, False]])
    rotation = [-6, 4, 0, 0, 0, 2]
    translation = [0, -4, 0, 0, 0, 0]
    np.testing.assert_array_equal(view.total, [rotation, translation])
    np.testing.assert_array_equal(view.groups[:, 0], [rotation, [0] * 6])
    np.testing.assert_array_equal(view.remainder, [[0] * 6, translation])
    assert not view.bad.any()


def test_overlap_and_cancellation(dtype):
    jacp = np.ones((1, 1, 4, 3), dtype)
    masks = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], bool)
    view = task_velocity_view(jacp, -jacp, np.array([[5, -2, -5, 2]], dtype), [0], masks)
    np.testing.assert_array_equal(view.groups[0], [[0] * 6, [-7] * 3 + [7] * 3, [0] * 6])
    np.testing.assert_array_equal(view.total, 0)
    np.testing.assert_array_equal(view.remainder, [[2] * 3 + [-2] * 3])
    assert not view.bad.any()


def test_remainder_not_subtracted(dtype):
    jac = np.ones((1, 1, 2, 3), dtype)
    view = task_velocity_view(jac, jac, np.array([[2**60, 1]], dtype), [0], [[True, False]])
    np.testing.assert_array_equal(view.remainder, 1)


def test_bad_rows_and_inactive_hold(dtype):
    jacp = np.ones((9, 2, 3, 3), dtype)
    jacr = np.full_like(jacp, 2)
    jacp[:, 1] = np.nan
    jacr[1, 0, 1, 0] = np.inf
    qvel = np.ones((9, 3), dtype)
    qvel[2, 0] = np.nan
    qvel[6] = [np.finfo(dtype).max, -np.finfo(dtype).max, np.finfo(dtype).max]
    jacr[6, 0] = 0
    qvel[8] = 0
    active = np.ones(9, bool)
    active[5] = False
    old = TaskVelocityView(np.full((9, 1, 6), -0.0, dtype), np.full((9, 6), 9, dtype),
                           np.full((9, 6), -3, dtype), np.ones(9, bool))
    with np.errstate(all='raise'):
        result = task_velocity_view(jacp, jacr, qvel, [0, 0, 0, -1, 2, -1, 0, 1, 0],
                                    [[True, False, True]], active=active, previous=old)
    np.testing.assert_array_equal(result.bad, [False, True, True, True, True, False, True, True, False])
    for actual, previous in zip(result[:3], old[:3], strict=True):
        assert actual[1:8].tobytes() == previous[1:8].tobytes()
        np.testing.assert_array_equal(actual[8], 0)
    np.testing.assert_array_equal(result.total[0], [3] * 3 + [6] * 3)
    np.testing.assert_array_equal(result.groups[0, 0], [2] * 3 + [4] * 3)
    np.testing.assert_array_equal(result.remainder[0], [1] * 3 + [2] * 3)


def test_no_tasks(dtype):
    jac = np.empty((2, 0, 1, 3), dtype)
    view = task_velocity_view(jac, jac, np.ones((2, 1), dtype), [0, 0], [[True]], active=[False, True])
    np.testing.assert_array_equal(view.bad, [False, True])
    for field in view[:3]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('invalid', [dict(task_ids=[0.0]), dict(group_mask=[[1]]), dict(active=[1]),
                                     dict(jacr=np.zeros((1, 1, 3, 1))), dict(qvel=np.ones((1, 1), np.float32))])
def test_invalid_inputs(invalid):
    jac = np.zeros((1, 1, 1, 3))
    args = dict(jacp=jac, jacr=jac, qvel=np.ones((1, 1)), task_ids=[0], group_mask=[[True]])
    with pytest.raises(ValueError):
        task_velocity_view(**(args | invalid))


def frame(nenv, tasks=3, nv=5, groups=3):
    rng = np.random.default_rng(148 + nenv)
    jacp, jacr = rng.normal(size=(2, nenv, tasks, nv, 3)).astype(np.float32)
    return dict(jacp=jacp, jacr=jacr, qvel=rng.normal(size=(nenv, nv)).astype(np.float32),
                task_ids=np.arange(nenv) % max(1, tasks), group_mask=rng.random((nenv, groups, nv)) < .35)


def history(nenv):
    rng = np.random.default_rng(48)
    return TaskVelocityView(rng.normal(size=(nenv, 3, 6)).astype(np.float32),
                            rng.normal(size=(nenv, 6)).astype(np.float32),
                            rng.normal(size=(nenv, 6)).astype(np.float32), np.ones(nenv, bool))


def check(actual, args):
    expected = task_velocity_view(**args)
    np.testing.assert_array_equal(actual.bad, expected.bad, strict=True)
    nenv, groups = expected.groups.shape[:2]
    enabled = args.get('active', np.ones(nenv, bool)) & ~expected.bad
    rows = np.flatnonzero(enabled)
    ids = args['task_ids'][rows]
    jac = np.concatenate([args[name][rows, ids] for name in ('jacp', 'jacr')], axis=-1)
    terms = abs(jac.astype(np.float64) * args['qvel'][rows, :, None])
    masks = np.broadcast_to(args['group_mask'], (nenv, groups, terms.shape[1]))[rows]
    magnitudes = (np.einsum('egv,evc->egc', masks, terms), terms.sum(axis=1),
                  terms.sum(axis=1, where=~masks.any(axis=1)[..., None]))
    for name, magnitude in zip(expected._fields[:3], magnitudes, strict=True):
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.dtype == target.dtype and value.shape == target.shape
        assert value[~enabled].tobytes() == target[~enabled].tobytes(), name
        error = abs(value[enabled].astype(np.float64) - target[enabled])
        ratio = error / (16 * np.finfo(np.float32).eps * (magnitude + 1))
        if ratio.size:
            assert ratio.max() <= 1, name


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def run(request, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.task_velocity_view import kernel
    programs = {}

    def execute(args):
        spec, data = kernel.bind(**args)
        program = kernel.build(spec)
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = program.simulate(data)
        else:
            if spec not in programs:
                folder = tmp_path_factory.mktemp('velocity')
                seed = frame(7, *spec)
                seed_data = kernel.bind(**seed)[1]
                first, launch = compile_replay(program, seed_data, folder)
                check(program.run(seed_data, lambda *inputs: first), seed)
                programs[spec] = program, launch
            compiled, launch = programs[spec]
            assert compiled is program
            actual = program.run(data, launch)
        check(actual, args)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dynamic_columns(run, nenv):
    from neuron_sim.sensors.observation.task_velocity_view import kernel
    args = frame(nenv)
    program = kernel.build(kernel.bind(**args)[0])
    before = run(args)
    args['task_ids'] = (args['task_ids'] + 1) % 3
    after = run(args)
    assert np.all(np.any(before.total != after.total, axis=1))
    args['group_mask'] = ~args['group_mask']
    changed = run(args)
    np.testing.assert_array_equal(changed.total, after.total)
    assert not np.array_equal(changed.groups, after.groups)
    assert kernel.build(kernel.bind(**args)[0]) is program


@pytest.mark.simulator
@pytest.mark.compiled
def test_many_batches(run):
    run(frame(2049))


@pytest.mark.simulator
@pytest.mark.compiled
def test_shuffled_tail(run):
    args = frame(129, 4, 23, 5)
    args['group_mask'][:, 0] = False
    args['qvel'] = args['qvel'][:, ::-1]
    first = run(args)
    order = np.random.default_rng(148).permutation(129)
    args = {key: value[order] for key, value in args.items()}
    args['previous'] = tuple(field[order] for field in first)
    args['active'] = np.arange(129) % 3 != 1
    args['task_ids'] = (args['task_ids'] + 2) % 4
    args['qvel'] *= -3
    run(args)


@pytest.mark.simulator
@pytest.mark.compiled
def test_overlap_cancellation(run):
    args = frame(1)
    args['jacp'].fill(1)
    args['jacr'].fill(-1)
    args['qvel'][0] = [5, -2, -5, 2, 0]
    args['group_mask'] = np.array([[1, 0, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0]], bool)
    result = run(args)
    np.testing.assert_array_equal(result.groups[0], [[0] * 6, [-7] * 3 + [7] * 3, [0] * 6])
    np.testing.assert_array_equal(result.total, 0)
    np.testing.assert_array_equal(result.remainder[0], [2] * 3 + [-2] * 3)


@pytest.mark.simulator
@pytest.mark.compiled
def test_uncovered_small_term(run):
    args = frame(7)
    args['jacp'].fill(1)
    args['jacr'].fill(1)
    args['qvel'][:] = [2**60, 1, 0, 0, 0]
    args['group_mask'][:] = [True, False, False, False, False]
    np.testing.assert_array_equal(run(args).remainder, 1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_isolation(run):
    args = frame(129)
    args.update(active=np.ones(129, bool), previous=history(129))
    args['previous'].total[1:5, 1] = -0.
    args['previous'].groups[4, 1, 3] = np.nan
    args['previous'].remainder[5, 0] = -np.inf
    args['active'][4] = False
    args['task_ids'][1:5] = [-1, 3, 2**32, -1]
    args['jacr'][5, 2, 1, 2] = np.nan
    args['jacp'][6, 1, 0, 1] = np.inf
    args['qvel'][7, 3] = -np.inf
    args['jacp'][127, 1, 0, 0] = np.inf
    args['jacr'][128, 0] = np.nan
    assert np.flatnonzero(run(args).bad).tolist() == [1, 2, 3, 5, 7, 127]


@pytest.mark.simulator
@pytest.mark.compiled
def test_hold_then_recover(run):
    args = frame(7)
    args['task_ids'] = np.array([0, 1, 2, 2**64 - 1, 1, 0, 2], np.uint64)
    args['active'] = np.arange(7) % 2 == 1
    initial = run(args)
    assert initial.bad[3]
    args.update(previous=initial, active=~args['active'])
    args['qvel'] *= -2
    assert not run(args).bad.any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('dest', ['groups', 'remainder', 'total'])
def test_overflow(run, dest):
    args = frame(7)
    args['previous'] = history(7)
    args['jacp'][0, 0] = 1
    args['jacr'][0, 0] = 0
    limit = np.finfo(np.float32).max
    args['qvel'][0] = [limit, -limit, limit, 0, 0]
    args['group_mask'][0] = [True, False, True, False, False]
    if dest == 'remainder':
        args['group_mask'][0] = ~args['group_mask'][0]
    if dest == 'total':
        args['qvel'][0, 1] = 0
        args['group_mask'][0] = [True, False, False, False, False]
    assert np.flatnonzero(run(args).bad).tolist() == [0]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('spec', [(2, 4, 0), (0, 4, 2), (2, 0, 2)])
def test_empty_axes(run, spec):
    run(frame(7, *spec))
