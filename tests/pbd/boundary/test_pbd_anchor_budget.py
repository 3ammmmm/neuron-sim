"""Closed-form anchor trajectories and independent XPBD multiplier checks, and a comparison of both NKI
execution levels with the reference and hand-settled trajectories.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_anchor_budget.reference import pbd_anchor_budget
from neuron_sim.pbd.boundary.pbd_anchor_budget.reference import pbd_anchor_budget as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, pairs=((0, 0),), envs=1, particles=1, drives=1):
    nodes = (envs, particles)
    rows = (envs, len(pairs))
    accounts = (envs, drives)
    return dict(timestep=1, position=np.zeros(nodes + (3,), dtype), velocity=np.zeros(nodes + (3,), dtype),
                acceleration=np.zeros(nodes + (3,), dtype), inv_mass=np.ones(nodes, dtype),
                bindings=np.array(pairs, int).reshape(-1, 2), previous_anchor=np.zeros(rows + (3,), dtype),
                current_anchor=np.zeros(rows + (3,), dtype), compliance=np.zeros(rows, dtype),
                valid=np.ones(nodes, bool), constraint_valid=np.ones(rows, bool), balance=np.full(accounts, 8, dtype),
                capacity=np.full(accounts, 10, dtype), recovery=np.full(accounts, 0.5, dtype))


def _reference_check(actual, reference):
    reference = np.asarray(reference, np.float64)
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference))
    ratio = np.abs(actual.astype(float) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('initial,force,work,left', [(8, 2, 4, 4), (4, 2, 4, 0), (1, 0.5, 1, 0), (0, 0, 0, 0)])
def test_single_axis(dtype, initial, force, work, left):
    case = _case(dtype)
    case['timestep'] = 0.5
    case['inv_mass'][:] = 2
    case['compliance'][:] = 0.5
    case['current_anchor'][..., 0] = 2
    case['balance'][:] = initial
    result = pbd_anchor_budget(**case)
    assert all(field.dtype == dtype for field in result)
    np.testing.assert_array_equal(result.position, [[[force / 2, 0, 0]]])
    np.testing.assert_array_equal(result.velocity, [[[force, 0, 0]]])
    np.testing.assert_array_equal(result.reaction_force, [[[-force, 0, 0]]])
    np.testing.assert_array_equal(result.work, [[work]])
    np.testing.assert_array_equal(result.balance, [[left]])


@pytest.mark.parametrize('fraction,initial,left', [(0, 0, 0), (0.25, 0, 0.5), (1, 9, 10)])
def test_regeneration(dtype, fraction, initial, left):
    case = _case(dtype)
    case['previous_anchor'][..., 0] = 3
    case['current_anchor'][..., 0] = 1
    case['balance'][:] = initial
    case['recovery'][:] = fraction
    result = pbd_anchor_budget(**case)
    np.testing.assert_array_equal(result.work, [[-2]])
    np.testing.assert_array_equal(result.balance, [[left]])
    np.testing.assert_array_equal(result.position, [[[1, 0, 0]]])


def test_round_trip_variable_step(dtype):
    case = _case(dtype)
    case['balance'][:] = 4
    case['compliance'][:] = 3
    case['current_anchor'][..., 0] = 4
    for step, endpoint, position, speed, work, balance in [
            (1, 4, 1, 1, 4, 0), (0.5, 2, 20/13, 14/13, -4/13, 2/13),
            (1, 0, 33/13, 1, 2/13, 0)]:
        case['timestep'] = step
        case['current_anchor'][..., 0] = endpoint
        result = pbd_anchor_budget(**case)
        _reference_check(result.position, [[[position, 0, 0]]])
        _reference_check(result.velocity, [[[speed, 0, 0]]])
        _reference_check(result.work, [[work]])
        _reference_check(result.balance, [[balance]])
        case.update(position=result.position, velocity=result.velocity, balance=result.balance,
                    previous_anchor=case['current_anchor'].copy())


def test_ordered_shared_account(dtype):
    case = _case(dtype, [(0, 0), (1, 0), (0, 1), (2, 0)], particles=3, drives=2)
    case['balance'][:] = [1, 8]
    case['current_anchor'][0, :, 0] = [2, 1, 2, 2]
    case['previous_anchor'][0, :, 0] = [0, 3, 0, 0]
    result = pbd_anchor_budget(**case)
    np.testing.assert_array_equal(result.work, [[1, -2, 3, 1]])
    np.testing.assert_array_equal(result.balance, [[0, 5]])
    np.testing.assert_array_equal(result.position[0, :, 0], [2, 1, 0.5])
    np.testing.assert_array_equal(result.reaction_force[0, :, 0], [-0.5, -1, -1.5, -0.5])


@pytest.mark.parametrize('start', [(2, 1, 0), (1, 3, 0)])
def test_zero_work_still_projects(dtype, start):
    case = _case(dtype)
    case['balance'][:] = 0
    case['previous_anchor'][:] = start
    case['current_anchor'][:] = [2, 1, 0]
    result = pbd_anchor_budget(**case)
    np.testing.assert_array_equal(result.position, case['current_anchor'])
    np.testing.assert_array_equal(result.work, [[0]])
    np.testing.assert_array_equal(result.balance, [[0]])


def test_release_fixed_padding_reset(dtype):
    case = _case(dtype, [(0, 0), (1, 0), (2, 1)], particles=3, drives=2)
    case['reset'] = np.array([[True, False]])
    case['position'][:] = [-0., 1, 2]
    case['velocity'][:] = 1
    case['inv_mass'][0, 0] = 0
    case['valid'][0, 1] = False
    case['constraint_valid'][0, 2] = False
    case['current_anchor'][:] = np.nan
    result = pbd_anchor_budget(**case)
    assert result.position[0, 0].tobytes() == case['position'][0, 0].tobytes()
    np.testing.assert_array_equal(result.position[0, 1:], [[0, 0, 0], [1, 2, 3]])
    np.testing.assert_array_equal(result.velocity[0, :2], 0)
    np.testing.assert_array_equal(result.balance, [[10, 8]])
    for field in (result.reaction_force, result.work):
        assert field.tobytes() == np.zeros_like(field).tobytes()


def _reference(case):
    step = float(case['timestep'])
    old = case['position'].astype(float)
    speed = case['velocity'].astype(float) + step * case['acceleration'].astype(float)
    predicted = old + step * speed
    projected = predicted.copy()
    force = np.zeros(case['current_anchor'].shape)
    work = np.zeros(case['compliance'].shape)
    ledger = np.where(case['reset'], case['capacity'], case['balance']).astype(float)
    for env in range(len(old)):
        for row, (node, drive) in enumerate(case['bindings']):
            if not case['constraint_valid'][env, row]:
                continue
            end = case['current_anchor'][env, row].astype(float)
            travel = end - case['previous_anchor'][env, row]
            weight = float(case['inv_mass'][env, node])
            alpha = float(case['compliance'][env, row]) / step**2
            delta = weight * (end - projected[env, node]) / (weight + alpha)
            limit = ledger[env, drive] * weight * step**2
            exhausted = delta @ travel > limit
            if exhausted:
                delta *= limit / (delta @ travel)
            projected[env, node] += delta
            force[env, row] = -delta / (weight * step**2)
            energy = (delta @ travel) / (weight * step**2)
            work[env, row] = energy
            if energy < 0:
                energy *= float(case['recovery'][env, drive])
            ledger[env, drive] = 0 if exhausted else min(case['capacity'][env, drive], ledger[env, drive] - energy)
    return predicted, projected, (projected - old) / step, force, work, ledger


@pytest.mark.parametrize('envs', [7, 129])
def test_mixed_batch(dtype, envs):
    case = _case(dtype, [(0, 1), (1, 0), (0, 0), (2, 1), (1, 1)], envs, 3, 2)
    rng = np.random.default_rng(73)
    case['timestep'] = 0.5
    for key in ('position', 'velocity', 'acceleration', 'previous_anchor', 'current_anchor'):
        case[key][:] = rng.uniform(-0.5, 0.5, case[key].shape)
    for key in ('compliance', 'balance', 'recovery'):
        case[key][:] = rng.uniform(0.125, 1, case[key].shape)
    case['capacity'][:] = 1
    case['inv_mass'][:] = rng.uniform(0.5, 2, (envs, 3))
    case['constraint_valid'][:] = rng.random((envs, 5)) > 0.1
    case['reset'] = rng.random((envs, 2)) < 0.25
    saved = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    expected = _reference(case)
    result = pbd_anchor_budget(**case)
    for key, value in saved.items():
        np.testing.assert_array_equal(case[key], value)
    for actual, ref in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        _reference_check(actual, ref)
    travel = case['current_anchor'] - case['previous_anchor']
    components = np.moveaxis(-result.reaction_force * travel, -1, 0)
    np.testing.assert_array_equal(result.work, components[0] + components[1] + components[2])
    assert np.all((result.balance >= 0) & (result.balance <= case['capacity']))
    for field in (result.work, result.reaction_force):
        np.testing.assert_array_equal(field[~case['constraint_valid']], 0)


def test_empty_table(dtype):
    case = _case(dtype, (), drives=0)
    case['acceleration'][:] = 2
    result = pbd_anchor_budget(**case)
    np.testing.assert_array_equal(result.position, [[[2, 2, 2]]])
    assert result.work.shape == result.balance.shape == (1, 0)


@pytest.mark.parametrize('key,value', [('compliance', -1), ('balance', 11), ('capacity', np.inf),
                                       ('recovery', 1.1), ('bindings', -1), ('previous_anchor', np.nan)])
def test_invalid_inputs(dtype, key, value):
    case = _case(dtype)
    case[key][:] = value
    with pytest.raises(ValueError):
        pbd_anchor_budget(**case)


def _kernel_check(data, actual, expected):
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == ref.shape and result.dtype == ref.dtype == np.float32
        delta = np.abs(result.astype(float) - ref)
        ratio = delta / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref.astype(float))))
        assert ratio.max(initial=0) <= 1, name
    dynamic = data['valid'] & (data['inv_mass'] > 0)
    nodes, drives = data['bindings'].T
    active = data['constraint_valid'] & dynamic[:, nodes]
    for result, ref in zip(actual[:3], expected[:3], strict=True):
        assert result[~dynamic].tobytes() == ref[~dynamic].tobytes()
    for result, ref in zip(actual[3:5], expected[3:5], strict=True):
        assert result[~active].tobytes() == ref[~active].tobytes()
    travel = data['current_anchor'][active] - data['previous_anchor'][active]
    np.testing.assert_array_equal(actual.work[active], -np.sum(actual.reaction_force[active] * travel, axis=1))
    for drive in range(expected.balance.shape[1]):
        silent = ~active[:, drives == drive].any(axis=1)
        assert actual.balance[silent, drive].tobytes() == expected.balance[silent, drive].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.boundary.pbd_anchor_budget import kernel as budget

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    kernels = {}

    def execute(data):
        expected = reference(**data)
        model, packed = budget.prepare(**data)
        if model not in kernels:
            kernels[model] = budget.build(model)
        kernel = kernels[model]
        assert 0 < kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'trn2':
                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                result = kernel.simulate_batch(*args)
            assert len(result) == 6 and all(array.shape[:2] == (128, 1) for array in result)
            batches.append(result)
        assert len(batches) == (packed.nenv + 127) // 128
        actual = budget.AnchorBudget(*(np.concatenate(parts)[:packed.nenv, 0, :ref.shape[1]].reshape(ref.shape)
                                       for parts, ref in zip(zip(*batches, strict=True), expected, strict=True)))
        _kernel_check(data, actual, expected)
        return actual

    return execute


def test_shared_settlement_order(run):
    data = _case(np.float32, [(0, 0), (1, 0), (0, 1), (2, 0)], particles=3, drives=2)
    data['balance'][:] = [1, 8]
    data['current_anchor'][0, :, 0] = [2, 1, 2, 2]
    data['previous_anchor'][0, :, 0] = [0, 3, 0, 0]
    result = run(data)
    np.testing.assert_array_equal(result.work, [[1, -2, 3, 1]])
    np.testing.assert_array_equal(result.position[0, :, 0], [2, 1, .5])
    np.testing.assert_array_equal(result.balance, [[0, 5]])
    data['bindings'][:, 1] = [1, 0, 0, 1]
    data['bindings'][:, 0] = [2, 0, 1, 2]
    assert not np.array_equal(run(data).balance, result.balance)


def test_round_trip_single_debit(run):
    data = _case(np.float32)
    data['balance'][:] = 4
    data['compliance'][:] = 3
    for step, endpoint in [(1, 4), (.5, 2), (1, 0)]:
        data['timestep'] = step
        data['current_anchor'][..., 0] = endpoint
        result = run(data)
        data.update(position=result.position, velocity=result.velocity, balance=result.balance,
                    previous_anchor=data['current_anchor'].copy())
    np.testing.assert_array_equal(result.balance, 0)


def test_carry_unspent_balance(run):
    data = _case(np.float32)
    for endpoint, remaining in [(1, 7), (3, 5)]:
        data['current_anchor'][..., 0] = endpoint
        result = run(data)
        np.testing.assert_array_equal(result.balance, remaining)
        data.update(position=result.position, velocity=result.velocity, balance=result.balance,
                    previous_anchor=data['current_anchor'].copy())


def test_reactivation_and_reset(run):
    data = _case(np.float32, envs=7)
    data['balance'][:] = 0
    data['constraint_valid'][::2] = False
    data['current_anchor'][:] = [1, 2, 0]
    data['previous_anchor'][::2] = np.nan
    first = run(data)
    data.update(position=first.position, velocity=first.velocity, balance=first.balance,
                previous_anchor=data['current_anchor'].copy(), reset=~data['constraint_valid'])
    data['constraint_valid'][:] = True
    data['current_anchor'][..., 0] = 2
    second = run(data)
    np.testing.assert_array_equal(second.balance[::2], 8)
    np.testing.assert_array_equal(second.balance[1::2], 0)


def test_fixed_and_padding(run):
    data = _case(np.float32, [(0, 0), (1, 0), (2, 1)], 7, 3, 2)
    data['position'][:, 0] = [-0., 3, -5]
    data['inv_mass'][:, 0] = 0
    data['valid'][:, 2] = False
    data['inv_mass'][:, 2] = np.nan
    data['acceleration'][:, ::2] = np.nan
    data['current_anchor'][:, ::2] = np.nan
    data['compliance'][:, ::2] = np.nan
    data['current_anchor'][:, 1] = [1, -1, .5]
    data['reset'] = np.ones_like(data['balance'], bool)
    data['balance'][:] = np.nan
    run(data)


def test_zero_work_empty_account(run):
    data = _case(np.float32, envs=7)
    data['balance'][:] = 0
    data['previous_anchor'][:] = [1, 3, 0]
    data['current_anchor'][:] = [2, 1, 0]
    result = run(data)
    np.testing.assert_array_equal(result.position, data['current_anchor'])
    np.testing.assert_array_equal(result.work, 0)


def test_recovery_cap(run):
    data = _case(np.float32, envs=7)
    data['previous_anchor'][..., 0] = 5
    data['current_anchor'][..., 0] = 2
    data['recovery'][:, 0] = [0, .125, .25, .5, .625, .75, 1]
    result = run(data)
    np.testing.assert_array_equal(result.work, -6)
    np.testing.assert_array_equal(result.balance[:, 0], [8, 8.75, 9.5, 10, 10, 10, 10])


@pytest.mark.parametrize('envs', [7, 129])
def test_mixed_vectors(run, envs):
    data = _case(np.float32, [(0, 1), (1, 0), (0, 0)], envs, 2, 2)
    rng = np.random.default_rng(173)
    data['timestep'] = .625
    for name in ('position', 'velocity', 'acceleration', 'current_anchor', 'previous_anchor'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    for name in ('inv_mass', 'compliance', 'balance', 'recovery'):
        data[name][:] = rng.uniform(.125, 1, data[name].shape)
    data['constraint_valid'][1::3, 1] = False
    data['reset'] = rng.random((envs, 2)) < .25
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    run(data)


def test_empty_bindings(run):
    data = _case(np.float32, [], 7, 2, 2)
    data['velocity'][:] = [.25, -.5, 1]
    data['reset'] = np.eye(7, 2, dtype=bool)
    run(data)


@pytest.mark.simulator
def test_public_nki_entry():
    from neuron_sim.pbd.boundary.pbd_anchor_budget import kernel as budget

    data = _case(np.float32, envs=129)
    data['current_anchor'][-1] = [4, -2, 1]
    _kernel_check(data, budget.pbd_anchor_budget(**data), reference(**data))
