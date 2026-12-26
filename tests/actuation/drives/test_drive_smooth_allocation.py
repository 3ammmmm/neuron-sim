"""Independent box-face enumeration and finite-round trajectories."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_smooth_allocation import reference as numpy_ref
from neuron_sim.actuation.drives.drive_smooth_allocation import reference as allocation
from tests.support import compiled


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    if request.param == 'nki':
        return None
    compiler = compiled.fresh()
    return compiler


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.actuation.drives.drive_smooth_allocation import kernel as allocation

    return allocation.build(nu=3, nv=2)


def _launch(backend, kernel, data):
    from tests.support import kernel_contract_checks as _testing

    count = len(data['target'])
    inputs = {}
    for name, shape in zip(kernel.input_names or kernel.reads, kernel.shapes, strict=True):
        tail = shape[2:] if name == 'actuator_moment' else (shape[2],)
        inputs[name] = np.broadcast_to(data[name], (count, *tail))
    batches = []
    for args in kernel.batches(SimpleNamespace(nenv=count, **inputs)):
        if backend is None:
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            path, outputs = backend.compile_trn2(kernel.function, *args, simulate_compiled=True)
            assert path and Path(path).stat().st_size > 0
        batches.append(outputs)
    physical = {name: np.concatenate(parts).reshape(-1, parts[0].shape[2])[:count]
                for name, parts in zip(kernel.output_names or kernel.writes, zip(*batches, strict=True), strict=True)}
    return tuple(physical.get(name, np.empty((count, 0), 'f')) for name in kernel.writes)


def _check(backend, kernel, data, rounds=None):
    expected = numpy_ref.run(**data, rounds=rounds)
    outputs = _launch(backend, kernel, data)
    assert len(outputs) == 4 and not np.shares_memory(outputs[0], outputs[3])
    np.testing.assert_array_equal(outputs[0].view(np.uint32), outputs[3].view(np.uint32))
    for _name, got, ref in zip(kernel.writes, outputs, expected, strict=True):
        assert got.dtype == np.float32 and got.shape == ref.shape and np.isfinite(got).all()
        if not got.size:
            continue
        error = abs(got.astype(np.float64) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(np.float64))))
        assert ratio.max() <= 1
    online = data['available']
    offline = ~np.broadcast_to(online, expected.actuator_force.shape).any(axis=1)
    for got, ref in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(got[offline].view(np.uint32), ref[offline].view(np.uint32))
    previous = np.where(online, data['previous'], 0)
    minimum = np.where(online, data['lower'] * data['derate'], 0)
    maximum = np.where(online, data['upper'] * data['derate'], 0)
    for sign, rate in ((-1, 'fall'), (1, 'rise')):
        limit = np.clip(previous + sign * np.where(online, data[rate], 0) * data['dt'], minimum, maximum)
        at_limit = expected.actuator_force == limit
        np.testing.assert_array_equal(outputs[0] == limit, at_limit)
        fixed = expected.actuator_force[at_limit]
        np.testing.assert_array_equal(outputs[0][at_limit].view(np.uint32), fixed.view(np.uint32))
    return outputs


def _inputs(count):
    rng = np.random.default_rng(120)
    shape = (count, 3)
    return dict(target=rng.uniform(-3, 3, (count, 2)).astype('f'),
                actuator_moment=rng.uniform(-1, 1, (count, 3, 2)).astype('f'),
                previous=rng.uniform(-1, 1, shape).astype('f'), dt=np.float32(.25),
                lower=np.full(shape, -2, 'f'), upper=np.ones(shape, 'f'),
                rise=rng.uniform(.5, 4, shape).astype('f'), fall=rng.uniform(.5, 4, shape).astype('f'),
                derate=rng.uniform(.25, 1, shape).astype('f'), available=np.ones(shape, bool),
                weight=rng.uniform(.5, 2, shape).astype('f'), change_weight=rng.uniform(.5, 2, shape).astype('f'),
                tracking_weight=rng.uniform(.25, 2, (count, 2)).astype('f'))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_runtime_transmission(backend, kernel, count):
    data = _inputs(count)
    data['available'][1::3, 1] = False
    data['available'][2::5] = False
    data['actuator_moment'][~data['available']] = np.nan
    data['previous'][~data['available']] = np.inf
    _check(backend, kernel, data)


def test_failure_recovery(backend, kernel):
    data = _inputs(7)
    data['target'][:] = [50, 20]
    data['actuator_moment'][:] = [[1, 0], [1, 1], [0, 1]]
    data['previous'][:] = .75
    data['rise'][:] = .5
    data['derate'][:] = 1
    data['available'][::2, 1] = False
    data['derate'][1::2, 0] = .125
    failed = _check(backend, kernel, data)
    np.testing.assert_array_equal(failed[3][::2, 1], 0)
    np.testing.assert_array_equal(failed[3][1::2, 0], .125)
    data['previous'] = failed[3]
    data['available'][:] = True
    data['derate'][:] = 1
    data['actuator_moment'][:, 1, 0] = 2
    recovered = _check(backend, kernel, data)
    np.testing.assert_array_equal(recovered[3][::2, 1], .125)
    np.testing.assert_array_equal(recovered[3][1::2, 0], .25)
    assert (recovered[2] > 0).all()


def test_history_cost(backend, kernel):
    data = _inputs(7)
    data['tracking_weight'][:] = 0
    data['previous'][:] = [.5, -.5, .25]
    data['derate'][:] = 1
    data['weight'][:] = 1
    data['change_weight'][:] = np.arange(7)[:, None]
    data['rise'][:] = data['fall'][:] = 4
    result = _check(backend, kernel, data)
    assert np.all(np.diff(result[0][:, 0]) > 0)


def test_zero_step(backend, kernel):
    data = _inputs(7)
    data['dt'] = np.float32(0)
    data['available'][::2, 0] = False
    data['derate'][1::2, 1] = 0
    _check(backend, kernel, data)


@pytest.mark.simulator
@pytest.mark.parametrize('nu', [0, 1])
def test_scalar_response(backend, nu):
    from neuron_sim.actuation.drives.drive_smooth_allocation import kernel as allocation

    data = dict(target=np.array([[-5], [3], [0]], 'f'), actuator_moment=np.ones((3, nu, 1), 'f'),
                previous=np.zeros((3, nu), 'f'), dt=np.float32(.5), lower=-2, upper=2, rise=1, fall=2,
                derate=1, available=True, weight=1, change_weight=1, tracking_weight=1)
    _check(backend, allocation.build(nu=nu, nv=1, G=2), data)


@pytest.mark.simulator
@pytest.mark.parametrize('rounds', [0, 1, 2, 3, 4, 9])
def test_block_then_release(backend, rounds):
    from neuron_sim.actuation.drives.drive_smooth_allocation import kernel as allocation

    data = dict(target=np.array([[-2, -10]], 'f'), actuator_moment=np.array([[[1, 0], [2, 1]]], 'f'),
                previous=np.zeros((1, 2), 'f'), dt=np.float32(1), lower=np.array([-5, -1], 'f'),
                upper=np.array([.5, 5], 'f'), rise=6, fall=6, derate=1, available=True, weight=0,
                change_weight=1, tracking_weight=1)
    result = _check(backend, allocation.build(nu=2, nv=2, rounds=rounds), data, rounds)
    np.testing.assert_array_equal(result[0][0] == [.5, -1], [1 <= rounds <= 3, rounds >= 2])


def _compare(value, expected, terms=None):
    scale = abs(expected) if terms is None else terms
    error = abs(value.astype(float) - expected)
    ratio = (error / (16 * np.finfo(value.dtype).eps * (1 + scale))).max(initial=0)
    assert ratio <= 1, (value, expected, ratio)
    return ratio


def _enumerate(moment, target, previous, low, high, tracking, weight, change):
    design = np.vstack((np.sqrt(tracking)[:, None] * moment.T, np.diag(np.sqrt(weight)), np.diag(np.sqrt(change))))
    goal = np.concatenate((np.sqrt(tracking) * target, np.zeros_like(previous), np.sqrt(change) * previous))
    choices = [[left] if left == right else [left, None, right] for left, right in zip(low, high, strict=True)]
    candidates = []
    for face in product(*choices):
        free = np.array([value is None for value in face], dtype=bool)
        force = np.array([0 if value is None else value for value in face], dtype=float)
        if free.any():
            basis, triangular = np.linalg.qr(design[:, free])
            force[free] = np.linalg.solve(triangular, basis.T @ (goal - design @ force))
        if np.all((low <= force) & (force <= high)):
            candidates.append((np.sum((design @ force - goal)**2), force))
    return min(candidates, key=lambda item: item[0])[1]


def _reference_check(dtype, target, moment, previous, *, dt=0.5, lower=-2, upper=2, rise=5, fall=6, derate=1,
                     available=True, weight=1, change_weight=1, tracking_weight=1):
    target, moment, previous = (np.asarray(value, dtype=dtype) for value in (target, moment, previous))
    inputs = [value.copy() for value in (target, moment, previous)]
    result = allocation.run(target, moment, previous, dt, lower, upper, rise, fall, derate=derate,
                            available=available, weight=weight, change_weight=change_weight,
                            tracking_weight=tracking_weight)
    for original, value in zip(inputs, (target, moment, previous), strict=True):
        np.testing.assert_array_equal(original, value)
    force, actual, unmet, history = result
    assert all(value.dtype == dtype and np.isfinite(value).all() for value in result)
    assert force.shape == history.shape == previous.shape
    assert actual.shape == unmet.shape == target.shape
    assert not np.shares_memory(force, history) and not np.shares_memory(history, previous)
    np.testing.assert_array_equal(history, force)
    available = np.broadcast_to(available, previous.shape)
    lower, upper, rise, fall, derate, weight, change = (
        np.broadcast_to(np.asarray(value, dtype=dtype), previous.shape)
        for value in (lower, upper, rise, fall, derate, weight, change_weight)
    )
    tracking = np.broadcast_to(np.asarray(tracking_weight, dtype=dtype), target.shape)
    ratios = []

    for env, valid in enumerate(available):
        low, high = np.zeros_like(previous[env]), np.zeros_like(previous[env])
        for axis in np.flatnonzero(valid):
            index = (env, axis)
            left, right = lower[index] * derate[index], upper[index] * derate[index]
            start = previous[index]
            low[axis] = max(left, start - fall[index] * dtype(dt))
            high[axis] = min(right, start + rise[index] * dtype(dt))
            if low[axis] > high[axis]:
                low[axis] = high[axis] = right if start > right else left
        assert np.all((low <= force[env]) & (force[env] <= high))
        fixed = low == high
        np.testing.assert_array_equal(force[env, fixed], low[fixed])
        arms = np.where(valid[:, None], moment[env], 0).astype(float)
        wanted = target[env].astype(float)
        expected = _enumerate(arms, wanted, previous[env].astype(float), low, high,
                              tracking[env].astype(float), weight[env].astype(float), change[env].astype(float))
        delivered = arms.T @ expected
        ratios.append(_compare(force[env], expected))
        ratios.append(_compare(actual[env], delivered, abs(arms.T) @ abs(expected)))
        ratios.append(_compare(unmet[env], wanted - delivered, abs(wanted) + abs(delivered)))
        if not valid.any():
            np.testing.assert_array_equal(actual[env], 0)
            np.testing.assert_array_equal(unmet[env], wanted)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [
    {},
    dict(weight=[0, 2, 1], change_weight=[3, 0, 1], tracking_weight=[2, 0.5]),
    dict(available=[False, True, True]),
    dict(available=False),
    dict(derate=[0, 0.25, 0.75], rise=0.125, fall=0.25),
    dict(lower=[-1, -3, 0], upper=[0, 1, 4], rise=[0, 1, 2], fall=[2, 0.5, 0]),
    dict(dt=0),
    dict(tracking_weight=[0, 1], weight=0),
])
def test_redundant(dtype, options):
    _reference_check(dtype, [[2, -3]], [[[1, 0], [0, 1], [1, -1]]], [[1, -1, 0.5]], **options)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_unreachable(dtype):
    result = _reference_check(dtype, [[50, -7]], [[[1, 0], [-2, 0], [0, 0]]], [[0, 0, 1]], derate=[0.5, 0.25, 1])
    np.testing.assert_array_equal(result.actuator_force[0, :2], [1, -0.5])
    np.testing.assert_array_equal(result.unmet, [[48, -7]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_actuators(dtype):
    _reference_check(dtype, [[2, 1]], np.empty((1, 0, 2)), np.empty((1, 0)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_unavailable_stale_data(dtype):
    result = allocation.run(np.array([[3]], dtype), np.array([[[np.nan], [1]]], dtype),
                            np.array([[np.nan, 0]], dtype), 1, -2, 2, 2, 2, available=[False, True])
    assert result.history[0, 0] == result.actuator_force[0, 0] == 0
    references = [np.array([[0, 1]]), np.array([[1]]), np.array([[2]]), np.array([[0, 1]])]
    for value, reference in zip(result, references, strict=True):
        _compare(value, reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_history_before_derating(dtype):
    _reference_check(dtype, [[-1]], [[[1], [1]]], [[2, 0]], derate=[0.5, 1], fall=[4, 1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_history_cost(dtype):
    result = _reference_check(dtype, [[0]], [[[1], [1]]], [[1, -1]], weight=1, change_weight=3)
    _compare(result.history, np.array([[0.75, -0.75]]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds', [0, 1, 2, 3, 4, 9])
def test_round_replay(dtype, rounds):
    """Free (2,-3) hits x=.5 at 1/4, then y=-1; gradient_x=1 releases x."""
    target = np.array([[-2, -10]], dtype)
    moment = np.array([[[1, 0], [2, 1]]], dtype)
    result = allocation.run(target, moment, np.zeros((1, 2), dtype), 1, [-5, -1], [0.5, 5], 6, 6,
                            weight=0, change_weight=1, rounds=rounds)
    path = [[0, 0], [0.5, -0.75], [0.5, -1], [0.5, -1], [0, -1]]
    expected = np.array(path[min(rounds, 4)])
    delivered = np.array([expected[0] + 2 * expected[1], expected[1]])
    references = [expected, delivered, target[0] - delivered, expected]
    for value, reference in zip(result, references, strict=True):
        _compare(value[0], reference)
    if rounds in (1, 2, 3):
        assert result.history[0, 0] == 0.5
    if rounds >= 2:
        assert result.history[0, 1] == -1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reversal_and_local_recovery(dtype):
    previous = np.zeros((2, 2), dtype)
    moment = np.ones((2, 2, 1), dtype)
    for target, online, capacity, expected in [
        (30, True, 1, [[1, 0.5], [1, 0.5]]),
        (30, False, 1, [[0, 1], [2, 1]]),
        (30, True, 0.125, [[1, 0.25], [2, 1.5]]),
        (-30, True, 1, [[0.5, -0.75], [1.5, 0.5]]),
        (-30, True, 1, [[0, -1.75], [1, -0.5]]),
    ]:
        result = _reference_check(dtype, [[target], [target]], moment, previous, rise=[2, 1], fall=[1, 2],
                                  available=[[online, True], [True, True]], derate=[[1, capacity], [1, 1]])
        np.testing.assert_array_equal(result.history, expected)
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_batch(dtype, nenv):
    rng = np.random.default_rng(20)
    shape = (nenv, 3)
    previous = rng.uniform(-1, 1, shape).astype(dtype)
    for _ in range(3):
        result = _reference_check(dtype, rng.uniform(-4, 4, (nenv, 2)), rng.uniform(-1, 1, (*shape, 2)), previous,
                                  derate=rng.random(shape), available=rng.random(shape) > 0.2,
                                  rise=rng.uniform(0, 3, shape), fall=rng.uniform(0, 3, shape),
                                  weight=rng.uniform(0.5, 2, shape), change_weight=rng.uniform(0.5, 2, shape),
                                  tracking_weight=rng.uniform(0.5, 2, (nenv, 2)))
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [
    dict(derate=1.1), dict(derate=-1), dict(weight=0, change_weight=0), dict(change_weight=-1),
    dict(tracking_weight=np.nan), dict(available=1), dict(rounds=-1), dict(rise=-1), dict(dt=np.inf),
    dict(lower=1), dict(previous=np.ones((1, 2))),
])
def test_invalid(dtype, invalid):
    inputs = dict(target=np.ones((1, 1), dtype), actuator_moment=np.ones((1, 1, 1), dtype),
                  previous=np.zeros((1, 1), dtype), dt=1, lower=-1, upper=1, rise=1, fall=1)
    with pytest.raises(ValueError):
        allocation.run(**(inputs | invalid))
