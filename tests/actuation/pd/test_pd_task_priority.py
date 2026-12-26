"""Independent end-velocity/feedback KKT checks for hierarchical PD.

The same runtime batches through the NKI simulator and the trn2 compiler simulator.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_task_priority import reference as pd_task_priority
from neuron_sim.actuation.pd.pd_task_priority import reference as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, jac, priority, target_vel, nenv=1, **changes):
    ntask, nv = np.shape(jac)[-2:]
    values = dict(mass_response=np.eye(nv), jac=jac, priority=priority, xpos=0, qvel=0, target_xpos=0,
                  target_vel=target_vel, kp=0, kd=1, timestep=1, force_min=-np.inf, force_max=np.inf,
                  enabled=True, weight=1)
    values.update(changes)
    shapes = dict(mass_response=(nv, nv), jac=(ntask, nv), qvel=(nv,), force_min=(nv,), force_max=(nv,), timestep=())
    types = dict(priority=int, enabled=bool)
    return {key: np.full((nenv, *shapes.get(key, (ntask,))), value, dtype=types.get(key, dtype))
            for key, value in values.items()}


def _reference(mass_response, jac, priority, xpos, qvel, target_xpos, target_vel, kp, kd, timestep,
               force_min, force_max, enabled, weight):
    """Solve for changes in joint velocity, endpoint forces and reaction multipliers."""
    mass = np.linalg.inv(mass_response)
    nv = len(qvel)
    force = np.zeros(nv)
    locked = force_min == force_max
    driven = enabled & (weight > 0) & ((kp + kd) > 0)
    history = np.empty_like(jac)
    stops = np.empty_like(jac, dtype=bool)
    for level in sorted(set(priority)):
        rows = (priority == level) & driven
        task = jac[rows]
        before = force.copy()
        initial = qvel + timestep * np.linalg.solve(mass, before)
        damping = np.diag((weight * (kd + timestep * kp))[rows])
        goal = (weight * (kp * (target_xpos - xpos) + kd * target_vel))[rows]
        prior = jac[(priority < level) & driven]
        for _ in range(nv + 1):
            constraints = np.vstack((prior, mass[locked]))
            if len(constraints) >= nv and np.linalg.matrix_rank(constraints) == nv:
                break
            fixed = np.r_[np.zeros(len(prior)), timestep * (force - before)[locked]]
            zeros = np.zeros((len(task), len(constraints)))
            system = np.block([
                [mass, -timestep * task.T, constraints.T],
                [damping @ task, np.eye(len(task)), zeros],
                [constraints, zeros.T, np.zeros((len(fixed), len(fixed)))],
            ])
            rhs = np.r_[np.zeros(nv), goal - damping @ task @ initial, fixed]
            change = np.linalg.lstsq(system, rhs, rcond=None)[0][:nv]
            trial = before + mass @ change / timestep
            trial[locked] = force[locked]
            hits = []
            for axis, value in enumerate(trial):
                bound = min(max(value, force_min[axis]), force_max[axis])
                if value != bound:
                    hits.append(((bound - force[axis]) / (value - force[axis]), axis, bound))
            if not hits:
                force = trial
                break
            fraction, axis, bound = min(hits)
            force += fraction * (trial - force)
            force[axis] = bound
            locked[axis] = True
        history[priority == level] = force
        stops[priority == level] = locked
    end = qvel + timestep * np.linalg.solve(mass, force)
    actual = jac @ end
    unmet = np.zeros_like(actual)
    unmet[driven] = ((kp * (target_xpos - xpos) + kd * target_vel)[driven]
                     / (kd + timestep * kp)[driven] - actual[driven])
    return actual, unmet, history, stops, force, end, locked


def _reference_compare(actual, expected):
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    if actual.dtype == np.float32:
        ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
        assert np.all(ratio <= 1), ratio.max()
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def _check(data):
    saved = {key: value.copy() for key, value in data.items()}
    result = pd_task_priority.step(**data)
    for key, value in data.items():
        np.testing.assert_array_equal(saved[key], value, strict=True)
    batch = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in data.items()}
    refs = [_reference(**{key: value[index] for key, value in batch.items()}) for index in range(len(data['jac']))]
    for actual, expected in zip(result, map(np.stack, zip(*refs, strict=True)), strict=True):
        if expected.dtype == bool:
            np.testing.assert_array_equal(actual, expected, strict=True)
        else:
            assert actual.dtype == data['jac'].dtype
            _reference_compare(actual, expected)
    assert np.all(result.layer_force >= data['force_min'][:, None])
    assert np.all(result.layer_force <= data['force_max'][:, None])
    return result


def test_conflict_no_direction(dtype):
    result = _check(_case(dtype, [[1], [1]], [0, 1], [2, -50]))
    np.testing.assert_array_equal(result.layer_force[:, 0], result.qfrc_actuator)
    _reference_compare(result.velocity, np.array([[1., 1.]]))
    _reference_compare(result.unmet, np.array([[1., -51.]]))


def test_orthogonal(dtype):
    result = _check(_case(dtype, np.eye(3), [9, 2, -3], [-4, 2, 6]))
    _reference_compare(result.qfrc_actuator, np.array([[-2., 1., 3.]]))


def test_shared_level_permutation(dtype):
    data = _case(dtype, [[1, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1]], [2, 2, 2, 4], [3, -2, -1, 4],
                 weight=[2, 1, 3, 1], kp=[1, 2, 0, 3], target_xpos=[1, 0, 0, -1], timestep=.25)
    original = _check(data)
    order = [2, 0, 3, 1]
    for key in ('jac', 'priority', 'xpos', 'target_xpos', 'target_vel', 'kp', 'kd', 'enabled', 'weight'):
        data[key] = data[key][:, order]
    changed = _check(data)
    _reference_compare(changed.layer_force, original.layer_force[:, order].astype(float))
    _reference_compare(changed.velocity, original.velocity[:, order].astype(float))


def test_secondary_preserves_primary(dtype):
    data = _case(dtype, [[1, 1, 0], [1, 0, 1], [1, 0, 0]], [0, 1, 2], [1, 4, -5],
                 mass_response=[[2, .25, 0], [.25, 1, .5], [0, .5, 1]], qvel=[.1, -.2, .5],
                 xpos=[1, 2, 3], target_xpos=[1.5, 1, 4], kp=[2, 3, 4], kd=[1, 0, 2], timestep=.2)
    result = _check(data)
    assert np.linalg.norm(np.diff(result.layer_force[0], axis=0), axis=1).min() > .1
    for count in (1, 2):
        data['enabled'][:] = np.arange(3) < count
        prefix = _check(data)
        _reference_compare(result.velocity[:, :count], prefix.velocity[:, :count].astype(float))


@pytest.mark.parametrize('sign', [-1, 1])
def test_refit_after_saturation(dtype, sign):
    data = _case(dtype, [[1, 1, 1], [0, 1, 0]], [0, 1], [sign * 8, -sign * 4],
                 force_min=[-.25, -.5, -10], force_max=[.25, .5, 10])
    result = _check(data)
    _reference_compare(result.qfrc_actuator, sign * np.array([[.25, .5, 3.625]]))
    np.testing.assert_array_equal(result.active, [[True, True, False]])


def test_secondary_hits_bound(dtype):
    result = _check(_case(dtype, [[1, 1, 1], [1, -1, 0]], [0, 1], [2, 8], force_max=[.75, 5, 5]))
    np.testing.assert_array_equal(result.layer_active[0, :, 0], [False, True])
    _reference_compare(result.velocity[:, 0], np.array([1.5]))
    assert result.qfrc_actuator[0, 2] > .5


def test_disabled_and_zero_rows(dtype):
    result = _check(_case(dtype, [[1], [1], [1], [0], [1]], [0, 0, 0, 0, 1], [1, 1, 1, 3, -2],
                          enabled=[0, 1, 1, 1, 1], kd=[1, 0, 1, 1, 1], weight=[1, 1, 0, 1, 1]))
    np.testing.assert_array_equal(result.unmet[0, :4], [0, 0, 0, 3])
    np.testing.assert_array_equal(result.layer_force[0, :4], 0)
    _reference_compare(result.qfrc_actuator, np.array([[-1.]]))


def test_locked_motors(dtype):
    data = _case(dtype, np.eye(2), [0, 1], [5, -4], qvel=[.25, -.5], force_min=0, force_max=0)
    result = _check(data)
    np.testing.assert_array_equal(result.qvel, data['qvel'])
    np.testing.assert_array_equal(result.layer_force, 0)
    assert result.active.all()


def test_blocked_row_with_spare_direction(dtype):
    data = _case(dtype, [[1, 2], [2, 4], [0, 1]], [0, 1, 2], [3, -100, 1],
                 mass_response=[[1, .25], [.25, 2]])
    result = _check(data)
    np.testing.assert_array_equal(result.layer_force[:, 0], result.layer_force[:, 1])
    assert result.velocity[0, 2] > .5


def test_one_sided_unused_motor(dtype):
    data = _case(dtype, np.eye(2), [0, 1], [1, 2], force_min=[-1, 0])
    result = _check(data)
    assert not result.active.any()
    _reference_compare(result.qfrc_actuator, np.array([[.5, 1.]]))


def test_simultaneous_stops(dtype):
    result = _check(_case(dtype, [[1, -1]], 0, 6, force_min=-.5, force_max=.5))
    np.testing.assert_array_equal(result.qfrc_actuator, [[.5, -.5]])
    assert result.active.all()


@pytest.mark.parametrize('nenv', [7, 129])
def test_heterogeneous(dtype, nenv):
    rng = np.random.default_rng(361)
    sample = rng.uniform(-.3, .3, (nenv, 3, 3))
    data = _case(dtype, [[1, 1, 0], [2, 2, 0], [1, 0, 1], [0, 1, 0]], [1, 1, 2, 3],
                 rng.uniform(-2, 2, (nenv, 4)), nenv, mass_response=np.eye(3) + sample @ sample.swapaxes(1, 2),
                 qvel=rng.uniform(-.3, .3, (nenv, 3)), kp=[1, 0, 2, 1], target_xpos=rng.random((nenv, 4)),
                 enabled=rng.random((nenv, 4)) > .2, timestep=rng.uniform(.1, .4, nenv),
                 force_min=[-.35, -2, -1], force_max=[.4, 2, 1])
    data['priority'][::3] = [3, 3, 2, 1]
    result = _check(data)
    order = rng.permutation(nenv)
    shuffled = pd_task_priority.step(**{key: value[order] for key, value in data.items()})
    for original, permuted in zip(result, shuffled, strict=True):
        np.testing.assert_array_equal(original[order], permuted, strict=True)


CASES = ('conflict', 'full_rank', 'joint', 'permuted', 'refit', 'locked', 'inactive', 'coupled',
         'simultaneous', 'secondary_limit', 'blocked', 'mixed')
LIMIT = 16 * np.finfo(np.float32).eps


def _batch():
    rng = np.random.default_rng(136)
    sample = rng.uniform(-.3, .3, (129, 2, 2))
    data = dict(mass_response=np.eye(2) + sample @ sample.swapaxes(1, 2),
                jac=np.broadcast_to([[1, 1], [1, -1], [0, 1]], (129, 3, 2)).copy(),
                priority=rng.integers(-2, 3, (129, 3)), xpos=rng.uniform(-1, 1, (129, 3)),
                qvel=rng.uniform(-.25, .25, (129, 2)), target_xpos=rng.uniform(-1, 1, (129, 3)),
                target_vel=rng.uniform(-2, 2, (129, 3)), kp=rng.uniform(0, 2, (129, 3)),
                kd=rng.uniform(.5, 2, (129, 3)), timestep=rng.uniform(.2, .6, 129),
                force_min=np.full((129, 2), -.65), force_max=np.full((129, 2), .8),
                enabled=rng.random((129, 3)) > .2, weight=rng.uniform(.4, 1.5, (129, 3)))
    defaults = dict(mass_response=np.eye(2), jac=[[1, 0], [0, 1], [1, 1]], priority=[-7, 3, 5], xpos=0,
                    qvel=0, target_xpos=0, target_vel=[2, -4, 6], kp=0, kd=1, timestep=1,
                    force_min=-np.inf, force_max=np.inf, enabled=True, weight=1)
    cases = [dict(jac=[[1, 0], [1, 0], [0, 1]], target_vel=[2, -50, 4], priority=[2**24, 2**24 + 1, 2**30]),
             dict(priority=[1, 1, 2]),
             dict(priority=[2, 2, 2], weight=[2, 1, 3], kp=[1, 2, 0], target_xpos=[-1, 1, 0], timestep=.25),
             {},
             dict(jac=[[1, 1], [0, 1], [1, 0]], target_vel=[8, -4, 1], force_max=[.25, 10]),
             dict(force_min=0, force_max=0, qvel=[.25, -.5]),
             dict(enabled=[0, 1, 1], weight=[1, 0, 1], kd=[1, 1, 0], qvel=[.5, -.75]),
             dict(mass_response=[[2, .25], [.25, 1]], qvel=[.1, -.2], kp=[2, 3, 4], kd=[1, 0, 2],
                  target_xpos=[1.5, 1, 4], timestep=.2),
             dict(jac=[[1, -1], [0, 1], [1, 0]], force_min=-.5, force_max=.5, target_vel=[6, 2, 3]),
             dict(jac=[[1, 1], [1, -1], [0, 1]], target_vel=[2, 8, -1], force_max=[.75, 5]),
             dict(jac=[[1, 2], [2, 4], [0, 1]], mass_response=[[1, .25], [.25, 2]], target_vel=[3, -100, 1])]
    for index, case in enumerate(cases):
        for key, value in (defaults | case).items():
            data[key][index] = value
    for key, values in data.items():
        values[3] = values[2][[2, 0, 1]] if values.ndim > 1 and values.shape[1] == 3 else values[2]
        if key != 'priority':
            data[key] = values.astype(np.float32)
    return data


def _compare(actual, expected):
    from neuron_sim.actuation.pd.pd_task_priority import kernel as device

    worst = 0.
    for name, got, ref in zip(device.BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and np.isfinite(got).all()
        if name.endswith('active'):
            np.testing.assert_array_equal(got, ref, err_msg=name)
        else:
            assert got.dtype == ref.dtype == np.float32
            ratio = abs(got.astype(np.float64) - ref) / (LIMIT * (1 + abs(ref.astype(np.float64))))
            assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
            worst = max(worst, ratio.max())
    for value, mask, ref in ((actual.layer_force, expected.layer_active, expected.layer_force),
                             (actual.qfrc_actuator, expected.active, expected.qfrc_actuator)):
        np.testing.assert_array_equal(value[mask == 1], ref[mask == 1])


def _compiled(kernel, data, directory):
    from tests.support import compiled

    compiler = compiled.fresh()
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        folder = directory.mktemp(f'batch{index}')
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    return numpy_ref.PriorityResult(*(np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
                                      for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True)))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runs(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_task_priority import kernel as device

    kernel = device.build(nv=2, ntask=3)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    batch = _batch()
    changed = {key: values[:7].copy() for key, values in batch.items()}
    changed['priority'][0] = [2, 1, 3]
    changed['priority'][6] = [3, -1, 2]
    changed['enabled'][6] = 1
    changed['force_max'][6] = [.125, .5]
    samples = []
    for inputs in (batch, changed, {key: value[-1:] for key, value in batch.items()}):
        data = device.bind(**inputs)
        expected = numpy_ref.step(**inputs)
        with patch.object(numpy_ref, 'step', side_effect=AssertionError('reference fallback')):
            if request.param == 'nki':
                witness = patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch)
                with _testing.simulator_only(), witness as run:
                    state = kernel.simulate(data)
                assert run.call_count == (data.nenv + 127) // 128
                actual = numpy_ref.PriorityResult(*(getattr(state, name) for name in kernel.writes))
            else:
                actual = _compiled(kernel, data, tmp_path_factory)
        samples.append((actual, expected))
    return samples


def _slice(result, selection):
    return numpy_ref.PriorityResult(*(value[selection] for value in result))


@pytest.mark.parametrize('case', CASES)
def test_response(runs, case):
    index = CASES.index(case)
    selection = slice(index, None if case == 'mixed' else index + 1)
    got, expected = (_slice(result, selection) for result in runs[0])
    _compare(got, expected)
    if case in ('conflict', 'blocked'):
        np.testing.assert_array_equal(got.layer_force[:, 0], got.layer_force[:, 1])
        assert abs(got.unmet[0, 1]) > 40
    if case in ('full_rank', 'coupled'):
        np.testing.assert_array_equal(got.layer_force[:, 1], got.layer_force[:, 2])
    if case == 'permuted':
        original = _slice(runs[0][0], slice(2, 3))
        reordered = numpy_ref.PriorityResult(*(value[:, [2, 0, 1]] if value.shape[1] == 3 else value
                                               for value in original))
        _compare(got, reordered)
    if case == 'refit':
        np.testing.assert_allclose(got.qfrc_actuator, [[.25, 3.875]], rtol=LIMIT, atol=LIMIT)
    if case in ('locked', 'inactive'):
        np.testing.assert_array_equal(got.layer_force, 0)
        np.testing.assert_array_equal(got.qvel, expected.qvel)
    if case == 'secondary_limit':
        np.testing.assert_array_equal(got.layer_active[0, :, 0], [0, 1, 1])
    if case == 'simultaneous':
        np.testing.assert_array_equal(got.qfrc_actuator, [[.5, -.5]])


def test_rebind_and_isolation(runs):
    original, changed, tail = runs
    _compare(*changed)
    _compare(*tail)
    for before, after, single in zip(original[0], changed[0], tail[0], strict=True):
        np.testing.assert_array_equal(before[1:6], after[1:6])
        np.testing.assert_array_equal(before[-1:], single)
    assert changed[0].active[6, 0] and not original[0].active[6, 0]
    assert changed[0].velocity[0, 0] < 0 < original[0].velocity[0, 0]


@pytest.mark.simulator
def test_nki_three_axis_refit():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_task_priority import kernel as device

    inputs = dict(mass_response=np.eye(3, dtype=np.float32)[None], jac=[[[1, 1, 1], [0, 1, 0]]],
                  priority=[0, 1], xpos=0, qvel=0, target_xpos=0, target_vel=[8, -4], kp=0, kd=1,
                  timestep=1, force_min=[-.25, -.5, -10], force_max=[.25, .5, 10])
    with _testing.simulator_only():
        got = device.step(**inputs)
    _compare(got, numpy_ref.step(**inputs))
    np.testing.assert_allclose(got.qfrc_actuator, [[.25, .5, 3.625]], rtol=LIMIT, atol=LIMIT)
