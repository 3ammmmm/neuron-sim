"""Compare both NKI execution paths with the float32 winding projection.

Independent disk/rectangle projections and analytic winding limits.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.shared_current_limit import reference as numpy_ref
from neuron_sim.actuation.drives.shared_current_limit import reference as shared_current_limit
from tests.support import compiled


def _case(case, nenv):
    rng = np.random.default_rng(185)
    shape = (nenv, 4)

    def sample(low, high, size=shape):
        return rng.uniform(low, high, size).astype(np.float32)

    data = dict(actuator_moment=sample(-3, 3, (*shape, 2)), target=[6, -5, 100, 8], lower=-10,
                upper=[10, 10, 3, 10], weight=[1, 4, 1, 1], torque_constant=[-2, 3, 0, 1],
                group_slots=[[1, -1, 0], [2, 3, -1]], budget=[25, 25], enabled=True)
    if case == 'tail':
        data.update(target=sample(-9, 9), lower=sample(-6, -1), upper=sample(1, 6), weight=sample(.25, 5),
                    torque_constant=sample(-3, 3), budget=sample(1, 28, (nenv, 2)), enabled=sample(0, 1) > .2)
    elif case == 'masked':
        data.update(group_slots=[[0, 2, 1], [-1, -1, -1]], target=[6, np.nan, -6, np.inf],
                    weight=[2, 0, 2, -1], enabled=[True, False, True, True], torque_constant=[0, np.inf, 2, np.nan],
                    budget=[18, 7])
        data['actuator_moment'][:, [1, 3]] = np.nan
    elif case in ('floor', 'infeasible'):
        data.update(target=[-8, 9, 4, -2], lower=[-7, 3, -6, -8], upper=[-4, 8, 7, 9], budget=[25, 0])
    elif case == 'box':
        data.update(target=[-9, 2, 8, 4], lower=[-7, 3, -6, -8], budget=[100, 50])
    elif case == 'wide':
        data.update(target=[1e18, -6, 6, 8], upper=[4, 8, 5, 10], weight=[1e12, 1e-12, 1e8, 1e8])
    elif case == 'three':
        data.update(group_slots=[[3, 0, 1], [2, -1, -1]], budget=[15, 100], weight=sample(.5, 3))
    for name, value in data.items():
        if name == 'group_slots':
            data[name] = np.array(value, np.int32)
        elif name != 'actuator_moment':
            size = (nenv, 2) if name == 'budget' else shape
            data[name] = np.broadcast_to(np.asarray(value, bool if name == 'enabled' else np.float32), size).copy()
    if case == 'infeasible':
        data['budget'][-1, 0] = 24
    return data


def _launch(kernel, data, level, folder):
    nenv = len(data['target'])
    slots = data['group_slots']
    fields = dict(data, group_slots=np.broadcast_to(slots, (nenv, *slots.shape[-2:])))
    if level == 'trn2':
        compiler = compiled.fresh()
    chunks = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        chunks.append([value.reshape(128 * kernel.G, -1) for value in outputs])
    return {name: np.concatenate(parts)[:nenv] for name, parts in zip(kernel.writes, zip(*chunks, strict=True),
                                                                     strict=True)}


def _kernel_check(data, actual, case):
    budget = data['budget']
    valid = np.ones_like(budget, bool)
    if case == 'infeasible':
        with pytest.raises(ValueError, match='infeasible'):
            numpy_ref.run(**data)
        valid[-1, 0] = False
        feasible = budget.copy()
        feasible[-1, 0] = 25
        expected = numpy_ref.run(**dict(data, budget=feasible))
    else:
        expected = numpy_ref.run(**data)
    reference = dict(expected._asdict(), valid=valid, remaining=budget - expected.group_load)
    for name, value in reference.items():
        result = actual[name]
        assert result.shape == value.shape
        if value.dtype == bool:
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, value, err_msg=name)
            continue
        assert result.dtype == np.float32
        scale = abs(value.astype(float))
        if name == 'remaining':
            scale = budget.astype(float) + expected.group_load
        if name == 'qfrc_actuator':
            terms = np.where(expected.actuator_force[..., None] != 0, data['actuator_moment'], 0.)
            scale = abs(terms.astype(float) * expected.actuator_force[..., None]).sum(axis=1)
        error = abs(result.astype(float) - value)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], value[worst])
    fixed = (expected.current == data['lower']) | (expected.current == data['upper']) | ~expected.limited
    fixed |= expected.current == 0
    np.testing.assert_array_equal(actual['current'][fixed], expected.current[fixed])
    np.testing.assert_array_equal(actual['actuator_force'][expected.actuator_force == 0], 0)
    assert np.all(actual['remaining'][valid] >= 0)
    np.testing.assert_array_equal(actual['remaining'], budget - actual['group_load'])
    for index, row in enumerate(data['group_slots']):
        ids = row[row >= 0]
        np.testing.assert_array_equal(actual['group_load'][:, index], (actual['current'][:, ids]**2).sum(axis=1))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [
    ('regroup', 1), ('box', 7), ('three', 9), ('masked', 7), ('floor', 1), ('infeasible', 7),
    ('wide', 1), ('tail', 129),
])
def test_projection(level, case, nenv, tmp_path):
    from neuron_sim.actuation.drives.shared_current_limit import kernel as device

    data = _case(case, nenv)
    _, nu, nv = data['actuator_moment'].shape
    ngroup, nslot = data['group_slots'].shape
    kernel = device.build(nu=nu, nv=nv, ngroup=ngroup, nslot=nslot)
    actual = _launch(kernel, data, level, tmp_path / 'first')
    _kernel_check(data, actual, case)
    if case == 'regroup':
        data['group_slots'][:] = [[3, 1, -1], [-1, 0, 2]]
        data['weight'][:] = [3, 1, 2, 4]
        data['upper'][:, 2] = 8
        second = _launch(kernel, data, level, tmp_path / 'second')
        _kernel_check(data, second, case)
        assert not np.array_equal(second['current'], actual['current'])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_invalid_groups(level, tmp_path):
    from neuron_sim.actuation.drives.shared_current_limit import kernel as device

    data = _case('box', 7)
    slots = np.broadcast_to(data['group_slots'], (7, 2, 3)).copy()
    slots[0, 0, 1] = 3
    slots[1, 1, 2] = -2
    slots[2, 0, 0] = 4
    data['weight'][3, 2] = 0
    data['lower'][4, 0] = 15
    data['actuator_moment'][5, 3, 1] = np.nan
    data['group_slots'] = slots
    for index in range(6):
        invalid = {key: value[index:index + 1] for key, value in data.items()}
        invalid['group_slots'] = slots[index]
        with pytest.raises(ValueError):
            numpy_ref.run(**invalid)
    kernel = device.build(nu=4, nv=2, ngroup=2, nslot=3)
    actual = _launch(kernel, data, level, tmp_path)
    np.testing.assert_array_equal(actual['valid'], [[0, 0], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [1, 1]])
    clean = {key: value[-1:] for key, value in data.items()}
    clean['group_slots'] = slots[-1]
    _kernel_check(clean, {key: value[-1:] for key, value in actual.items()}, 'clean')


def _disk(goal, lower, upper, weight, budget):
    """Minimize on each rectangle edge and on the free circular arc."""
    boxed = np.clip(goal, lower, upper)
    if boxed @ boxed <= budget:
        return boxed
    candidates = []
    for axis, other in ((0, 1), (1, 0)):
        for edge in (lower[axis], upper[axis]):
            if edge**2 > budget:
                continue
            extent = math.sqrt(budget - edge**2)
            left, right = max(-extent, lower[other]), min(extent, upper[other])
            if left <= right:
                point = goal.copy()
                point[axis], point[other] = edge, np.clip(goal[other], left, right)
                candidates.append(point)

    radius = math.sqrt(budget)
    left, right = 0., math.pi / 2
    for _ in range(60):
        angle = (left + right) / 2
        cosine, sine = math.cos(angle), math.sin(angle)
        point = radius * np.array([cosine, sine])
        gradient = weight * (point - abs(goal))
        if gradient @ [-sine, cosine] < 0:
            left = angle
        else:
            right = angle
    point = np.copysign(point, goal)
    if np.all((lower <= point) & (point <= upper)):
        candidates.append(point)
    return min(candidates, key=lambda candidate: weight @ (candidate - goal)**2)


def _reference_check(result, moment, target, constant, slots, budget, expected, groups):
    dtype = target.dtype
    torque = expected * np.asarray(constant, float)
    terms = moment * torque[..., None]
    load = np.zeros(groups.shape)
    for group, row in enumerate(slots):
        ids = [index for index in row if index >= 0]
        load[:, group] = (expected[:, ids]**2).sum(axis=1)
        np.testing.assert_array_equal(result.group_load[:, group], (result.current[:, ids]**2).sum(axis=1))
    assert np.all(result.group_load <= budget)
    peak = 0.
    for actual, reference in zip(result[:4], (expected, torque, terms.sum(axis=1), load), strict=True):
        assert actual.shape == reference.shape and actual.dtype == dtype
        scale = abs(terms).sum(axis=1) if actual is result.qfrc_actuator else abs(reference)
        ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        peak = max(peak, ratio.max(initial=0))
        assert np.all(ratio <= 1), (ratio.max(), actual, reference)
    np.testing.assert_array_equal(result.group_limited, groups, strict=True)
    np.testing.assert_array_equal(result.limited, expected != target, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_disk_constraints(dtype, nenv):
    rng = np.random.default_rng(85)
    shape = (nenv, 4)
    moment = rng.uniform(-2, 2, (*shape, 3)).astype(dtype)
    target = rng.uniform(-8, 8, shape).astype(dtype)
    lower = rng.uniform(-6, -1, shape).astype(dtype)
    upper = rng.uniform(1, 6, shape).astype(dtype)
    weight = rng.uniform(.25, 5, shape).astype(dtype)
    constant = rng.uniform(.2, 3, 4).astype(dtype)
    slots = np.array([[3, -1, 1], [-1, -1, -1], [2, 0, -1]])
    budget = rng.uniform(1, 24, (nenv, 3)).astype(dtype)
    if nenv == 129:
        target[-1, [3, 1]] = [3, -4]
        upper[-1, 3], lower[-1, 1], budget[-1, 0] = 5, -5, 25
    inputs = moment, target, lower, upper, weight, constant, slots, budget
    saved = [value.copy() for value in inputs]
    result = shared_current_limit.run(*inputs)
    for value, original in zip(inputs, saved, strict=True):
        np.testing.assert_array_equal(value, original)
    expected = np.zeros(shape, float)
    demand = np.zeros_like(budget, dtype=float)
    for env, group in np.ndindex(budget.shape):
        ids = slots[group][slots[group] >= 0]
        if ids.size:
            args = [value[env, ids].astype(float) for value in (target, lower, upper, weight)]
            expected[env, ids] = _disk(*args, float(budget[env, group]))
            demand[env, group] = np.sum(np.clip(*args[:3])**2)
    assert np.all((lower <= result.current) & (result.current <= upper))
    thresholds = np.count_nonzero(abs(demand - budget) < 16 * np.finfo(dtype).eps * (budget + 1))
    assert thresholds <= .01 * budget.size
    _reference_check(result, moment, target, constant, slots, budget, expected, demand > budget)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('constant', [[0, 0, 0, 0], [1, 2, 3, 4]])
def test_current_not_power(dtype, constant):
    moment = np.array([[[1, 0], [1, 1], [-1, 2], [0, -1]]], dtype)
    target = np.array([[6, -6, -6, 6]], dtype)
    slots = [[0, 1, 2, 3]]
    result = shared_current_limit.run(moment, target, -10, 10, 2, constant, slots, 18)
    expected = np.sign(target.astype(float)) * math.sqrt(18 / 4)
    _reference_check(result, moment, target, constant, slots, 18, expected, np.array([[True]]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('goal,lower,upper,weight,budget,expected,tight', [
    ([6, -5], -9, 9, [1, 4], 25, [3, -4], True),
    ([100, 8], -10, [3, 10], 1, 25, [3, 4], True),
    ([6, 8], -10, [5, 10], 1, 25, [3, 4], True),
    ([-8, 9], [-7, 3], [-4, 8], 1, 25, [-4, 3], True),
    ([-8, 9], [-7, 3], [-4, 8], 1, 150, [-7, 8], False),
    ([-1, 2], [2, -4], [2, 6], 1, 5, [2, 1], True),
    ([2, -3], -8, 8, 1, 0, [0, 0], True),
    ([1, -2], -4, 4, 1, 12, [1, -2], False),
    ([1e18, -6], -8, [4, 8], [1e12, 1e-12], 25, [4, -3], True),
])
def test_known_optimum(dtype, goal, lower, upper, weight, budget, expected, tight):
    moment = np.array([[[2, -1], [-3, 1]]], dtype)
    target = np.array([goal], dtype)
    constant, slots = [2, 3], [[1, 0]]
    result = shared_current_limit.run(moment, target, lower, upper, weight, constant, slots, budget)
    _reference_check(result, moment, target, constant, slots, budget, np.array([expected], float),
                     np.array([[tight]]))
    endpoints = (expected == np.asarray(lower)) | (expected == np.asarray(upper)) | (target[0] == expected)
    np.testing.assert_array_equal(result.current[0, endpoints], np.array(expected)[endpoints])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_unlisted(dtype):
    moment = np.array([[[2], [np.nan], [np.inf]], [[np.nan], [-3], [np.nan]]], dtype)
    target = np.array([[4, np.nan, -1], [np.inf, -3, np.nan]], dtype)
    enabled = np.array([[True, False, True], [False, True, True]])
    with np.errstate(all='raise'):
        result = shared_current_limit.run(moment, target, [[1, 9, 8], [9, -6, 9]], 6, [[1, 0, 0], [0, 1, 0]],
                                          [2, 3, np.nan], [[-1, 0, 1], [-1, -1, -1]], [4, 1], enabled)
    np.testing.assert_array_equal(result.current, [[2, 0, 0], [0, -2, 0]])
    np.testing.assert_array_equal(result.actuator_force, [[4, 0, 0], [0, -6, 0]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[8], [18]])
    np.testing.assert_array_equal(result.group_load, [[4, 0], [4, 0]])
    np.testing.assert_array_equal(result.group_limited, [[True, False], [True, False]])
    np.testing.assert_array_equal(result.limited, [[True, False, False], [False, True, False]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_groups(dtype):
    result = shared_current_limit.run(np.empty((7, 0, 2), dtype), np.empty((7, 0), dtype), -2, 2, 1, 1,
                                      np.empty((3, 0), int), 1)
    assert result.current.shape == (7, 0) and result.group_load.shape == (7, 3)
    for field in result:
        assert not field.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_infeasible_batch(dtype):
    target = np.array([[2, -2], [1, -3]], dtype)
    with pytest.raises(ValueError, match='infeasible'):
        shared_current_limit.run(np.ones((2, 2, 1), dtype), target, [3, -8], [7, -4], 1, 1, [[0, 1]], [[30], [24]])
    np.testing.assert_array_equal(target, [[2, -2], [1, -3]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [
    dict(lower=6), dict(upper=np.nan), dict(weight=0), dict(weight=-1), dict(weight=np.inf),
    dict(budget=-1), dict(budget=np.nan), dict(torque_constant=np.inf), dict(enabled=1),
    dict(group_slots=[[0, 0]]), dict(group_slots=[[-2]]), dict(group_slots=[[2]]), dict(group_slots=[[0.]]),
])
def test_invalid(dtype, invalid):
    params = dict(lower=-5, upper=5, weight=1, torque_constant=1, group_slots=[[0, 1]], budget=3)
    with pytest.raises(ValueError):
        shared_current_limit.run(np.ones((1, 2, 1), dtype), np.ones((1, 2), dtype), **(params | invalid))
