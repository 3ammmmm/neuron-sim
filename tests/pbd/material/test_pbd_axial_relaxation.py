"""Analytic holds and a scalar force-space recurrence for Maxwell chains, then the kernel against the reference.

The kernel cases make full-step comparisons for the two CPU-accessible NKI execution levels.
"""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_axial_relaxation.reference import pbd_axial_relaxation
from neuron_sim.pbd.material.pbd_axial_relaxation.reference import pbd_axial_relaxation as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype, terms=None, rounds=1):
    expected = np.asarray(expected, float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    bound = 16 * np.finfo(dtype).eps * rounds * (1 + scale)
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _exact(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _pair(dtype, iterations=3):
    position = np.array([[[-0., 0, 0], [1.5, 0, 0]]], dtype)
    return dict(timestep=dtype(0.25), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.zeros((1, 2), dtype),
                rest_length=np.ones((1, 1), dtype), equilibrium_stiffness=np.array([[2]], dtype),
                branch_stiffness=np.array([[[4]]], dtype), relaxation_time=np.array([[[0.5]]], dtype),
                history=np.zeros((1, 1, 1), dtype), endpoints=np.array([[0, 1]]),
                valid=np.ones((1, 2), bool), constraint_valid=np.ones((1, 1), bool), iterations=iterations)


@pytest.mark.parametrize('iterations', [0, 1, 7])
def test_step_hold_unload(dtype, iterations):
    data = _pair(dtype, iterations)
    elapsed = 0
    previous = 0.75
    for duration in (0.125, 0.25, 0.0625, 0.5):
        data['timestep'] = dtype(duration)
        result = pbd_axial_relaxation(**data)
        elapsed += duration
        spring = 0.5 * math.exp(-elapsed / 0.5)
        energy = 0.25 + 2 * spring**2
        _reference_check(result.history, [[[0.5 - spring]]], dtype)
        _reference_check(result.branch_force, [[[4 * spring]]], dtype)
        _reference_check(result.tension, [[1 + 4 * spring]], dtype)
        _reference_check(result.stored_energy, [[energy]], dtype)
        _reference_check(result.dissipation, [[previous - energy]], dtype)
        _exact(result.position, data['position'])
        _exact(result.velocity, data['velocity'])
        _exact(result.multiplier, np.zeros((1, 1), dtype))
        data['history'] = result.history
        previous = energy
    data['position'][0, 1, 0] = 1
    unloaded = pbd_axial_relaxation(**data)
    before = 0.5 * (1 - math.exp(-elapsed / 0.5))
    after = before * math.exp(-1)
    _reference_check(unloaded.history, [[[after]]], dtype)
    _reference_check(unloaded.tension, [[-4 * after]], dtype)
    _reference_check(unloaded.stored_energy, [[2 * after**2]], dtype)
    _reference_check(unloaded.dissipation, [[2 * (before**2 - after**2)]], dtype)


@pytest.mark.parametrize('iterations', [1, 6])
@pytest.mark.parametrize('weights', [(0, 1), (0.5, 1.5)])
def test_multibranch_projection(dtype, iterations, weights):
    data = _pair(dtype, iterations)
    data['inv_mass'][0] = weights
    data.update(branch_stiffness=np.array([[[2, 5]]], dtype), relaxation_time=np.array([[[1, 0.125]]], dtype),
                history=np.array([[[-0.125, 0.25]]], dtype))
    result = pbd_axial_relaxation(**data)
    slow, fast = 2 * math.exp(-0.25), 5 * math.exp(-2)
    pull = (1 + slow * 0.625 + fast * 0.25) / (1 + sum(weights) * (2 + slow + fast) / 16)
    movement = np.array([[[weights[0], 0, 0], [-weights[1], 0, 0]]]) * pull / 16
    _reference_check(result.position, data['position'] + movement, dtype)
    _reference_check(result.velocity, 4 * movement, dtype)
    _reference_check(result.multiplier, [[-pull / 16]], dtype)
    _reference_check(result.tension, [[pull]], dtype)
    extension = 0.5 - sum(weights) * pull / 16
    forces = np.array([slow * (extension + 0.125), fast * (extension - 0.25)])
    _reference_check(result.branch_force[0, 0], forces, dtype)
    _reference_check(result.history[0, 0], extension - forces / [2, 5], dtype)
    if not weights[0]:
        _exact(result.position[:, 0], data['position'][:, 0])


def _reference(timestep, position, velocity, acceleration, inv_mass, rest_length, equilibrium_stiffness,
               branch_stiffness, relaxation_time, history, endpoints, valid, constraint_valid, iterations):
    step = float(timestep)
    original = position.astype(float)
    predicted = np.where(valid[..., None], original, 0.)
    moving = valid & (inv_mass > 0)
    predicted[moving] += step * (velocity[moving].astype(float) + step * acceleration[moving].astype(float))
    points = predicted.copy()
    speed = np.zeros_like(points)
    updated = history.astype(float)
    forces = np.zeros_like(updated)
    multiplier, tension, stored, lost = np.zeros((4, *rest_length.shape))
    for row in range(len(points)):
        pulls = [0.] * len(endpoints)
        for _ in range(iterations):
            for edge, (left, right) in enumerate(endpoints):
                slot = (row, edge)
                if not (constraint_valid[slot] and valid[row, left] and valid[row, right]):
                    continue
                first, second = float(inv_mass[row, left]), float(inv_mass[row, right])
                distance = math.dist(points[row, left], points[row, right])
                if not distance or not first + second:
                    continue
                modulus = float(equilibrium_stiffness[slot])
                offset = 0.
                for branch in range(history.shape[-1]):
                    index = (*slot, branch)
                    rate = float(branch_stiffness[index]) * math.exp(-step / float(relaxation_time[index]))
                    modulus += rate
                    offset += rate * float(history[index])
                if not modulus:
                    continue
                target = float(rest_length[slot]) + offset / modulus
                mobility = (first + second) * step**2
                free = distance + mobility * pulls[edge]
                pull = (free - target) / (mobility + 1 / modulus)
                direction = (points[row, right] - points[row, left]) / distance
                shift = (pull - pulls[edge]) * step**2 * direction
                points[row, left] += first * shift
                points[row, right] -= second * shift
                pulls[edge] = pull
                multiplier[slot] = -step**2 * pull
        for edge, (left, right) in enumerate(endpoints):
            if not (constraint_valid[row, edge] and valid[row, left] and valid[row, right]):
                continue
            slot = (row, edge)
            extension = math.dist(points[row, left], points[row, right]) - float(rest_length[slot])
            tension[slot] = float(equilibrium_stiffness[slot]) * extension
            stored[slot] = 0.5 * tension[slot] * extension
            for branch in range(history.shape[-1]):
                index = (*slot, branch)
                stiffness = float(branch_stiffness[index])
                spring = extension - float(history[index])
                relaxed = spring * math.exp(-step / float(relaxation_time[index]))
                updated[index] = extension - relaxed
                forces[index] = stiffness * relaxed
                tension[slot] += forces[index]
                stored[slot] += 0.5 * stiffness * relaxed**2
                lost[slot] += 0.5 * stiffness * (spring**2 - relaxed**2)
    speed[moving] = (points[moving] - original[moving]) / step
    return predicted, points, speed, multiplier, updated, forces, tension, stored, lost


def _compare(data):
    dtype = data['position'].dtype
    expected = _reference(**data)
    snapshot = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = pbd_axial_relaxation(**data)
    for name, value in snapshot.items():
        _exact(data[name], value)
    for name, actual, ref in zip(result._fields, result, expected, strict=True):
        if name == 'velocity':
            terms = (abs(expected[1]) + abs(data['position'].astype(float))) / float(data['timestep'])
            _reference_check(actual, ref, dtype, terms, max(1, data['iterations']))
        else:
            _reference_check(actual, ref, dtype)
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    _exact(result.position[stationary], expected[0][stationary].astype(dtype))
    _exact(result.velocity[stationary], np.zeros_like(result.velocity[stationary]))
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['endpoints']].all(axis=-1)
    _exact(result.history[inactive], data['history'][inactive])
    for field in (result.multiplier, result.branch_force, result.tension, result.stored_energy, result.dissipation):
        _exact(field[inactive], np.zeros_like(field[inactive]))
    assert np.all(result.dissipation >= 0) and np.all(result.stored_energy >= 0)
    return result


@pytest.mark.parametrize('count,iterations', [(1, 0), (7, 1), (129, 4)])
def test_variable_chain(dtype, count, iterations):
    rng = np.random.default_rng(81)
    vectors = (count, 4, 3)
    edges = (count, 3)
    branches = (*edges, 3)
    position = rng.uniform(-0.1, 0.1, vectors)
    position[:, :, 0] += [-1.5, -0.5, 0.5, 1.5]
    data = dict(position=position.astype(dtype), velocity=rng.uniform(-0.2, 0.2, vectors).astype(dtype),
                acceleration=rng.uniform(-0.5, 0.5, vectors).astype(dtype),
                inv_mass=rng.uniform(0.3, 1.5, (count, 4)).astype(dtype),
                rest_length=rng.uniform(0.6, 1.2, edges).astype(dtype),
                equilibrium_stiffness=rng.uniform(0.2, 1.1, edges).astype(dtype),
                branch_stiffness=rng.uniform(0.1, 1.2, branches).astype(dtype),
                relaxation_time=rng.uniform(0.05, 1.5, branches).astype(dtype),
                history=rng.uniform(-0.25, 0.25, branches).astype(dtype),
                endpoints=np.array([[0, 1], [2, 1], [2, 3]]), valid=np.ones((count, 4), bool),
                constraint_valid=np.ones(edges, bool), iterations=iterations)
    data['inv_mass'][::2, 0] = 0
    data['valid'][2::5, 3] = False
    data['constraint_valid'][3::7, 1] = False
    for duration in (0.125, 0.375, 0.0625):
        data['timestep'] = dtype(duration)
        result = _compare(data)
        data.update(position=result.position, velocity=result.velocity, history=result.history)


@pytest.mark.parametrize('case', ['elastic', 'maxwell', 'disabled', 'invalid', 'coincident', 'empty', 'zero'])
def test_reference_limits(dtype, case):
    data = _pair(dtype)
    data['inv_mass'][0, 1] = 1
    data['history'].fill(0.125)
    if case == 'elastic':
        for name in ('history', 'branch_stiffness', 'relaxation_time'):
            data[name] = data[name][..., :0]
    elif case == 'maxwell':
        data['equilibrium_stiffness'].fill(0)
    elif case in ('disabled', 'invalid'):
        data['constraint_valid' if case == 'disabled' else 'valid'][0, 0] = False
        data['relaxation_time'].fill(np.nan)
    elif case == 'coincident':
        data['position'].fill(0)
    elif case == 'empty':
        data['endpoints'] = data['endpoints'][:0]
        for name in ('history', 'branch_stiffness', 'relaxation_time', 'equilibrium_stiffness',
                     'constraint_valid', 'rest_length'):
            data[name] = data[name][:, :0]
        data['velocity'][0, 1] = [1, 2, 3]
    else:
        data['equilibrium_stiffness'].fill(0)
        data['branch_stiffness'].fill(0)
    result = _compare(data)
    if case not in ('elastic', 'maxwell'):
        _exact(result.position, result.predicted_position)
        _exact(result.multiplier, np.zeros_like(result.multiplier))


@pytest.mark.parametrize('name,value', [('timestep', 0), ('iterations', True), ('branch_stiffness', -1),
                                        ('equilibrium_stiffness', np.inf), ('relaxation_time', 0),
                                        ('history', np.nan), ('endpoints', 2)])
def test_bad_inputs(dtype, name, value):
    data = _pair(dtype)
    if isinstance(data[name], np.ndarray):
        data[name].fill(value)
    else:
        data[name] = value
    with pytest.raises(ValueError):
        pbd_axial_relaxation(**data)


def _kernel_check(data, actual, expected):
    assert actual._fields == expected._fields
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['endpoints']].all(axis=-1)
    locked = fixed[:, data['endpoints']].all(axis=-1)
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == ref.dtype == np.float32 and result.shape == ref.shape
        mask = fixed if name in expected._fields[:3] else inactive
        if name == 'multiplier':
            mask = mask | locked
        assert result[mask].tobytes() == ref[mask].tobytes(), name
        assert np.array_equal(np.isnan(result), np.isnan(ref))
        assert np.array_equal(np.isposinf(result), np.isposinf(ref))
        assert np.array_equal(np.isneginf(result), np.isneginf(ref))
        terms = abs(ref.astype(float))
        rounds = 1
        if name == 'velocity':
            terms = abs(expected.position.astype(float)) + abs(data['position'].astype(float))
            terms /= float(data['timestep'])
            rounds = max(1, data['iterations'])
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + terms)
        finite = np.isfinite(ref)
        ratio = abs(result[finite].astype(float) - ref[finite]) / bound[finite]
        assert ratio.max(initial=0) <= 1, name
    assert np.all(actual.stored_energy >= 0) and np.all(actual.dissipation >= 0)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.material.pbd_axial_relaxation import kernel as axial
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    kernels = {}
    launches = count()

    def execute(data):
        expected = reference(**data)
        model, packed = axial.prepare(**data)
        if model not in kernels:
            kernels[model] = axial.build(model)
        kernel = kernels[model]
        assert kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'trn2':
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                outputs = kernel.simulate_batch(*args)
            assert len(outputs) == 9 and all(tile.shape[:2] == (128, 1) for tile in outputs)
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        actual = axial.unpack(batches, data['position'], data['history'])
        _kernel_check(data, actual, expected)
        return actual

    return execute


@pytest.mark.parametrize('iterations', [0, 3])
def test_load_hold_unload(run, iterations):
    data = _pair(np.float32, iterations)
    for step, length in ((.125, 1.5), (.25, 1.5), (.0625, 1.)):
        data['timestep'] = np.float32(step)
        data['position'][0, 1, 0] = length
        result = run(data)
        data.update(position=result.position.copy(), velocity=result.velocity, history=result.history)
    assert result.tension.item() < 0


@pytest.mark.parametrize('envs,rounds', [(1, 1), (7, 4), (129, 2)])
def test_shared_chain(run, envs, rounds):
    rng = np.random.default_rng(181)

    def sample(low, high, *shape):
        return rng.uniform(low, high, (envs, *shape)).astype(np.float32)

    position = sample(-.15, .15, 3, 3)
    position[:, :, 0] += [-1., 0., 1.]
    data = dict(timestep=np.float32(.2), position=position, velocity=sample(-.3, .3, 3, 3),
                acceleration=sample(-.5, .5, 3, 3), inv_mass=sample(.2, 1.6, 3), rest_length=sample(.6, 1.3, 2),
                equilibrium_stiffness=sample(.2, 1.5, 2), branch_stiffness=sample(.1, 1.5, 2, 3),
                relaxation_time=sample(.02, 2., 2, 3), history=sample(-.3, .3, 2, 3),
                endpoints=np.array([[0, 1], [2, 1]]), valid=np.ones((envs, 3), bool),
                constraint_valid=np.ones((envs, 2), bool), iterations=rounds)
    data['inv_mass'][::2, 0] = 0
    data['constraint_valid'][1::5, 0] = False
    data['valid'][3::7, 2] = False
    data['inv_mass'][~data['valid']] = np.nan
    for name in ('relaxation_time', 'history', 'branch_stiffness', 'rest_length'):
        data[name][~data['constraint_valid']] = np.nan
    result = run(data)
    if envs == 7:
        data.update(timestep=np.float32(.125), position=result.position, velocity=result.velocity,
                    history=result.history, relaxation_time=sample(.05, .8, 2, 3))
        run(data)


def test_separated_time_scales(run):
    data = _pair(np.float32, 1)
    data.update(branch_stiffness=np.array([[[2., 1., 3.]]], np.float32),
                relaxation_time=np.array([[[2.**24, .25, .001]]], np.float32), history=np.zeros((1, 1, 3), np.float32))
    result = run(data)
    assert 0 < result.history[0, 0, 0] < np.finfo(np.float32).eps
    assert result.history[0, 0, 2] == .5
    assert result.branch_force[0, 0, 2] == 0


@pytest.mark.parametrize('case', ['elastic', 'empty', 'coincident', 'zero', 'two-branch'])
def test_kernel_limits(run, case):
    data = _pair(np.float32, 2)
    data['inv_mass'][0, 1] = 1
    data['history'].fill(.125)
    if case == 'elastic':
        for name in ('history', 'relaxation_time', 'branch_stiffness'):
            data[name] = data[name][..., :0]
    elif case == 'empty':
        data['endpoints'] = data['endpoints'][:0]
        for name in ('history', 'relaxation_time', 'branch_stiffness', 'rest_length', 'equilibrium_stiffness',
                     'constraint_valid'):
            data[name] = data[name][:, :0]
        data['velocity'][0, 1] = [1, 2, 3]
    elif case == 'coincident':
        data['position'].fill(0)
    elif case == 'zero':
        data['branch_stiffness'].fill(0)
        data['equilibrium_stiffness'].fill(0)
    else:
        data.update(branch_stiffness=np.array([[[2, 5]]], np.float32),
                    relaxation_time=np.array([[[1, .125]]], np.float32), history=np.array([[[-.125, .25]]], np.float32))
    result = run(data)
    if case in ('empty', 'coincident', 'zero'):
        assert result.position.tobytes() == result.predicted_position.tobytes()
        assert result.multiplier.tobytes() == np.zeros_like(result.multiplier).tobytes()
