"""Scalar breakpoint reference for priority supply allocation, and float32 comparisons on both NKI execution
paths."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_power_priority import reference as drive_power_priority
from neuron_sim.actuation.drives.drive_power_priority import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _split(indices, room, weights, budget):
    order = sorted((idx for idx in indices if room[idx] > 0), key=lambda idx: room[idx] / weights[idx])
    result = {}
    for offset, idx in enumerate(order):
        rest = order[offset:]
        level = budget / math.fsum(weights[item] for item in rest)
        if level <= room[idx] / weights[idx]:
            result.update((item, level * weights[item]) for item in rest)
            break
        result[idx] = room[idx]
        budget -= room[idx]
    return result


def _group(indices, demand, cap, minimum, priority, weight, budget):
    room = {idx: min(cap[idx], demand[idx]) for idx in indices}
    floor = {idx: min(minimum[idx], room[idx]) for idx in indices}
    grants = dict.fromkeys(indices, 0.)
    for level in sorted({priority[idx] for idx in indices}, reverse=True):
        tier = [idx for idx in indices if priority[idx] == level]
        cost = math.fsum(floor[idx] for idx in tier)
        if cost > budget:
            grants.update(_split(tier, floor, weight, budget))
            return grants
        for idx in tier:
            grants[idx] = floor[idx]
            room[idx] -= floor[idx]
        budget -= cost
    residual = {idx: demand[idx] - grants[idx] for idx in indices}
    for idx, extra in _split(indices, room, residual, budget).items():
        grants[idx] += extra
    return grants


def _reference_check(moment, speed, candidate, slots, budget, minimum, priority, weight=1, cap=np.inf, efficiency=1,
                     enabled=True):
    args = tuple(map(np.asarray, (moment, speed, candidate, slots, budget, minimum, priority,
                                  weight, cap, efficiency, enabled)))
    originals = [arg.copy() for arg in args]
    with np.errstate(divide='raise', invalid='raise'):
        result = drive_power_priority.run(*args)
    for arg, original in zip(args, originals, strict=True):
        np.testing.assert_array_equal(arg, original)
    dtype = speed.dtype
    nenv, _, nv = moment.shape
    budget = np.broadcast_to(np.asarray(budget, dtype), (nenv, len(slots))).astype(float)
    minimum, weight, cap, efficiency = (np.broadcast_to(np.asarray(value, dtype), candidate.shape).astype(float)
                                        for value in (minimum, weight, cap, efficiency))
    priority, enabled = (np.broadcast_to(value, candidate.shape) for value in (priority, enabled))
    velocity, force, request, power, vel_scale = np.zeros((5, *candidate.shape))
    load, load_scale = np.zeros((2, nenv, nv))
    used = np.zeros_like(budget)
    for env in range(nenv):
        for group, row in enumerate(slots):
            indices = [idx for idx in row if idx >= 0 and enabled[env, idx]]
            for idx in indices:
                terms = [float(coeff) * float(rate) for coeff, rate in zip(moment[env, idx], speed[env], strict=True)]
                velocity[env, idx] = math.fsum(terms)
                vel_scale[env, idx] = math.fsum(map(abs, terms))
                force[env, idx] = candidate[env, idx]
                request[env, idx] = max(0., force[env, idx] * velocity[env, idx]) / efficiency[env, idx]
            grants = _group(indices, request[env], cap[env], minimum[env], priority[env], weight[env],
                            budget[env, group])
            used[env, group] = math.fsum(grants.values())
            for idx, watts in grants.items():
                power[env, idx] = watts
                if request[env, idx] > 0:
                    force[env, idx] *= watts / request[env, idx]
                for axis in range(nv):
                    term = float(moment[env, idx, axis]) * force[env, idx]
                    load[env, axis] += term
                    load_scale[env, axis] += abs(term)

    eps = 16 * np.finfo(dtype).eps
    expected = (velocity, force, load, request, power, request - power, used)
    scales = (vel_scale, abs(force), load_scale, request, power, request + power, used)
    peak = 0.
    for actual, reference, scale in zip(result, expected, scales, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual.astype(float) - reference) / (eps * (scale + 1))
        assert np.all(ratio <= 1), (ratio.max(), actual, reference)
        peak = max(peak, ratio.max(initial=0))
    assert np.all(result.group_used <= budget + eps * (budget + 1))
    assert np.all((result.allocated_power >= 0) & (result.allocated_power <= cap))
    assert np.all(result.unmet_power >= 0)
    np.testing.assert_array_equal(result.actuator_force[request == 0], force[request == 0])
    np.testing.assert_array_equal(result.allocated_power[power == 0], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('budget, expected', [
    (0, [0, 0, 0, 0]), (3, [0, 3, 0, 0]), (4, [0, 4, 0, 0]),
    (8, [1, 4, 3, 0]), (12, [2, 4, 6, 0]), (14, [2, 4, 8, 0]), (15, [2, 4, 9, 0]),
    (17, [2, 4, 9, 2]), (19, [2, 4, 9, 4]), (29.5, [6, 7, 9.5, 7]), (40, [10]*4), (50, [10]*4),
])
def test_tiers(dtype, budget, expected):
    result = _reference_check(np.ones((1, 4, 1), dtype), np.ones((1, 1), dtype), np.full((1, 4), 10, dtype),
                              [[3, 1, 2, 0]], budget, [2, 4, 9, 4], [1, 3, 1, -1], [1, 7, 3, 8])
    np.testing.assert_array_equal(result.allocated_power, [expected])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_repeated_release(dtype):
    result = _reference_check(np.ones((1, 4, 1), dtype), np.ones((1, 1), dtype), np.full((1, 4), 20, dtype),
                              [[0, 1, 2, 3]], 24, 1, [4, 3, 2, 1], [9, 3, 2, 1], [2, 7, 7.375, 20])
    np.testing.assert_array_equal(result.allocated_power, [[2, 7, 7.375, 7.625]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stall_brake_and_groups(dtype):
    moment = np.array([[[1, 0], [-1, 0], [0, 1], [2, 0], [1, 1], [np.nan, 1], [1, 1]]], dtype)
    candidate = np.array([[8, -6, 11, -2, 5, np.nan, 12]], dtype)
    result = _reference_check(moment, np.array([[2, 0]], dtype), candidate, [[0, 2, 3], [-1]*3, [1, 4, 5]],
                              [0, 99, 10], 100, [0, 1, 3, 2, 2, 3, 4], cap=[9, 20, 1, 0, 2, 3, 4],
                              efficiency=[1, .5, 1, .5, 1, 1, 1], enabled=[True]*5 + [False, True])
    np.testing.assert_array_equal(result.actuator_force, [[0, -2, 11, -2, 1, 0, 0]])
    np.testing.assert_array_equal(result.group_used, [[0, 0, 10]])
    np.testing.assert_array_equal(result.unmet_power, [[16, 16, 0, 0, 8, 0, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_and_permuted(dtype, nenv):
    rng = np.random.default_rng(733)
    shape = (nenv, 9)
    moment = rng.integers(-3, 4, (*shape, 3)).astype(dtype)
    speed = rng.integers(-4, 5, (nenv, 3)).astype(dtype) / 2
    candidate = rng.integers(-8, 9, shape).astype(dtype)
    slots = np.array([[0, 2, 6, 1, 4], [5, -1, 3, 7, -1], [-1]*5])
    budget = rng.integers(0, 45, (nenv, 3))
    params = (rng.integers(0, 18, shape), rng.integers(-1, 3, shape), rng.integers(1, 6, shape),
              rng.integers(0, 30, shape), rng.choice([.5, .8, 1.], shape), rng.random(shape) > .15)
    original = _reference_check(moment, speed, candidate, slots, budget, *params)
    env = rng.permutation(nenv)
    ids = rng.permutation(shape[1])
    mapped = np.where(slots < 0, -1, np.argsort(ids)[slots])
    shuffled = _reference_check(moment[env][:, ids], speed[env], candidate[env][:, ids], mapped, budget[env],
                                *(value[env][:, ids] for value in params))
    for field in ('actuator_velocity', 'actuator_force', 'requested_power', 'allocated_power', 'unmet_power'):
        np.testing.assert_array_equal(getattr(shuffled, field), getattr(original, field)[env][:, ids])
    np.testing.assert_array_equal(shuffled.group_used, original.group_used[env])
    _reference_check(moment, speed, candidate, slots[::-1, ::-1], budget[:, ::-1], *params)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [
    {'group_slots': [[0], [0]]}, {'group_slots': [[-2]]}, {'group_slots': [[1]]},
    {'drive_budget': -1}, {'minimum_power': np.nan}, {'priority': 1.5}, {'weight': 0},
    {'power_limit': -1}, {'drive_efficiency': 0}, {'drive_efficiency': 1.1}, {'enabled': 1},
])
def test_invalid_parameters(dtype, invalid):
    params = dict(group_slots=[[0]], drive_budget=1, minimum_power=0, priority=1)
    with pytest.raises(ValueError):
        drive_power_priority.run(np.ones((1, 1, 1), dtype), np.ones((1, 1), dtype), np.ones((1, 1), dtype),
                                 **(params | invalid))


def _inputs(case, nenv):
    shape = (nenv, 6)
    moment = np.zeros((*shape, 3), np.float32)
    moment[:, :, 0] = 1
    speed = np.ones((nenv, 3), np.float32)
    force = np.full(shape, 10, np.float32)
    slots = [[3, 1, 2, 0], [-1] * 4]
    budget = [8, 99]
    minimum = [2, 4, 9, 4, 0, 0]
    priority = [1, 3, 1, -1, 0, 0]
    weight = [1, 7, 3, 8, 1, 1]
    cap, efficiency, enabled = np.inf, 1, True
    if case == 'recycle':
        force.fill(20)
        budget, minimum, cap = [24, 0], 1, [2, 7, 7.375, 20, 0, 0]
    elif case == 'tied':
        priority, minimum, weight = -3, [1, 2, 7, 8, 0, 0], [8, 5, 1, 2, 1, 1]
    elif case == 'signed':
        priority = [16777216, -2147483648, 16777217, 2147483647, -1, -1]
        budget, minimum = [7, 0], 4
    elif case == 'brake':
        slots = [[1, -1, 2, 3], [4, 0, -1, -1]]
        moment[:, 1, 0] = -1
        moment[:, 2] = 0
        moment[:, 4:] = np.nan
        force[:] = [8, -6, 11, -2, np.nan, np.nan]
        budget, efficiency, enabled = [4, 0], .5, [True] * 4 + [False, True]
    elif case == 'full':
        slots = [[-1, 5, 3, 2], [4, -1, 1, 0]]
        budget, cap = [100, 100], [0, 1, 20, 10, 4, np.inf]
    elif case == 'mixed':
        rng = np.random.default_rng(731)
        moment[:] = rng.integers(-3, 4, moment.shape)
        speed[:] = rng.integers(-4, 5, speed.shape) / 2
        force[:] = rng.integers(-8, 9, shape)
        slots = [[4, 2, 0, 1], [-1, 5, 3, -1]]
        budget = rng.integers(0, 45, (nenv, 2))
        minimum = rng.integers(0, 18, shape)
        priority = rng.integers(-2, 3, shape)
        weight = rng.integers(1, 7, shape)
        cap = rng.integers(0, 30, shape)
        efficiency = rng.choice([.5, .8, 1.], shape)
        enabled = rng.random(shape) > .15
    return moment, speed, force, slots, budget, minimum, priority, weight, cap, efficiency, enabled


@pytest.fixture(scope='module')
def builds():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_power_priority import kernel as power

    spec = power.PowerSpec(6, 3, 2, 4)
    kernels = {group: spec.cache((_conv.__name__, power.BINDING.segment, group), lambda group=group:
                                 power.build(spec, G=group)) for group in (1, 16)}
    return spec, kernels


def _compiled(kernel, frame, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, inputs in enumerate(kernel.batches(frame)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        assert np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    return {name: np.concatenate(parts).reshape(-1, getattr(frame, name).shape[1])[:frame.nenv]
            for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)}


def _check(actual, expected, frame):
    request, allocated = expected.requested_power, expected.allocated_power
    ceiling = np.minimum(request, frame.power_limit)
    saturated = (request > 0) & (allocated == ceiling)
    np.testing.assert_array_equal(actual['saturated'], saturated)
    assert np.all(actual['allocated_power'] >= 0)
    assert np.all(actual['allocated_power'] <= frame.power_limit)
    assert np.all(actual['unmet_power'] >= 0)
    for name, reference in expected._asdict().items():
        value = actual[name]
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        scale = abs(reference.astype(float))
        if name == 'unmet_power':
            scale = request.astype(float) + allocated
        elif name == 'qfrc_actuator':
            moment = np.where(expected.actuator_force[..., None] != 0, frame.actuator_moment, 0.)
            scale = abs(moment.astype(float) * expected.actuator_force[..., None]).sum(axis=1)
        ratio = abs(value.astype(float) - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert np.all(ratio <= 1), (name, worst, value[worst], reference[worst])
    for name, mask in [('actuator_force', request == 0), ('allocated_power', allocated == 0)]:
        np.testing.assert_array_equal(actual[name][mask], getattr(expected, name)[mask])


def _execute(builds, frame, backend, tmp_path, group=1):
    from neuron_sim.runtime import conv as _conv

    spec, kernels = builds
    kernel = kernels[group]
    if backend == 'trn2':
        return _compiled(kernel, frame, tmp_path)
    if group == 1:
        result, info = _conv.run_segment(spec, frame, kernel.segment)
        assert info['executed'] == 'simulator'
        assert info['instructions']['DMA'] == 19 * ((frame.nenv + 127) // 128)
    else:
        result = kernel.simulate(frame)
    return {name: getattr(result, name) for name in kernel.writes}


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('tiers', 1), ('recycle', 7), ('tied', 1), ('signed', 7),
                                       ('brake', 7), ('full', 1), ('mixed', 129), ('mixed', 2048)])
def test_priority(builds, case, nenv, backend, tmp_path):
    from neuron_sim.actuation.drives.drive_power_priority import kernel as power

    args = _inputs(case, nenv)
    shape, frame = power.bind(*args)
    assert shape == builds[0]
    actual = _execute(builds, frame, backend, tmp_path, 16 if nenv == 2048 else 1)
    expected = numpy_ref.run(*args)
    _check(actual, expected, frame)
    if case in ('tiers', 'recycle', 'signed'):
        grants = {'tiers': [1, 4, 3, 0], 'recycle': [2, 7, 7.375, 7.625], 'signed': [0, 0, 3, 4]}
        np.testing.assert_array_equal(expected.allocated_power[0, :4], grants[case])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_same_launch_regroup(builds, backend, tmp_path):
    from neuron_sim.actuation.drives.drive_power_priority import kernel as power

    args = _inputs('mixed', 7)
    other = (*args[:3], [[1, 2, -1, 3], [0, 4, 5, -1]], [5, 17], args[5], -args[6], *args[7:])
    frames = [power.bind(*inputs)[1] for inputs in (args, other)]
    changes = {name: np.concatenate([getattr(frame, name) for frame in frames])
               for name in power.BINDING.reads + power.BINDING.writes}
    combined = frames[0].replace(nenv=14, **changes)
    actual = _execute(builds, combined, backend, tmp_path)
    for start, inputs, frame in zip((0, 7), (args, other), frames, strict=True):
        _check({name: value[start:start + 7] for name, value in actual.items()}, numpy_ref.run(*inputs), frame)
