"""Closed-form pair response and dense velocity projection checks.

Compare actual NKI and trn2 instruction simulations to the reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_directional_damping.reference import pbd_directional_damping
from neuron_sim.pbd.core.pbd_directional_damping.reference import pbd_directional_damping as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype, terms=None, rounds=1):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    bound = 16 * np.finfo(dtype).eps * rounds * (1 + scale)
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _reference_pair(dtype):
    return dict(position=np.array([[[0, 0, 0], [3, 4, 0]]], dtype),
                velocity=np.array([[[0, 0, 0], [3, 4, 0]]], dtype), inv_mass=np.array([[1, 0.25]], dtype),
                endpoints=np.array([[0, 1]]), valid=np.ones((1, 2), bool), constraint_valid=np.ones((1, 1), bool),
                damping=0.5, iterations=2)


@pytest.mark.parametrize('factor,rounds', [(1, 1), (0.5, 3), (0, 2), (1, 0)])
@pytest.mark.parametrize('sign', [-1, 1])
def test_pair(dtype, factor, rounds, sign):
    data = _reference_pair(dtype)
    data.update(damping=factor, iterations=rounds)
    data['velocity'] *= sign
    result = pbd_directional_damping(**data)
    retained = (1 - factor)**rounds
    relative = sign * np.array([3., 4., 0.])
    center = 0.8 * relative
    expected = center + np.array([[-0.8], [0.2]]) * retained * relative
    _reference_check(result.velocity[0], expected, dtype)
    _reference_check(result.stretch_rate, [[5 * sign]], dtype)
    _reference_check(result.impulse, [[4 * sign * (1 - retained)]], dtype)
    _reference_check(result.dissipation, [10 * (1 - retained**2)], dtype)
    np.testing.assert_array_equal(result.reaction_impulse, 0)
    left, right = result.velocity[0].astype(float)
    _reference_check(left + 4 * right, 4 * relative, dtype)
    if not rounds or not factor:
        np.testing.assert_array_equal(result.velocity, data['velocity'])


@pytest.mark.parametrize('motion', ['transverse', 'spin', 'translation', 'zero', 'coincident', 'fixed', 'disabled'])
def test_reference_no_response(dtype, motion):
    data = _reference_pair(dtype)
    if motion == 'transverse':
        data['velocity'][0, 1] = [-4, 3, 2]
    elif motion == 'spin':
        data['velocity'][:] = np.cross([2, 1, -3], data['position']) + [1, 2, 3]
    elif motion == 'translation':
        data['velocity'][:] = [2, 3, 1]
    elif motion == 'zero':
        data['velocity'][:] = 0
    elif motion == 'coincident':
        data['position'][:] = 0
    elif motion == 'fixed':
        data['inv_mass'][:] = 0
    else:
        data['constraint_valid'][:] = False
    with np.errstate(all='raise'):
        result = pbd_directional_damping(**data)
    expected = np.zeros_like(data['velocity']) if motion == 'fixed' else data['velocity']
    np.testing.assert_array_equal(result.velocity.view('u1'), expected.view('u1'))
    for field in (result.stretch_rate, result.impulse, result.reaction_impulse, result.dissipation):
        np.testing.assert_array_equal(field, 0)


def test_fixed_support(dtype):
    data = _reference_pair(dtype)
    data['inv_mass'][0, 0] = 0
    data['velocity'][0, 0] = [9, 2, 7]
    data['velocity'][0, 1, 2] = 6
    result = pbd_directional_damping(**data)
    np.testing.assert_array_equal(result.velocity[0, 0], 0)
    _reference_check(result.velocity[0, 1], [0.75, 1, 6], dtype)
    _reference_check(result.reaction_impulse, [[[9, 12, 0], [0, 0, 0]]], dtype)
    _reference_check(result.dissipation, [46.875], dtype)


def test_full_damping_star(dtype):
    data = _reference_pair(dtype)
    data.update(position=np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]]], dtype),
                velocity=np.zeros((1, 5, 3), dtype), inv_mass=np.ones((1, 5), dtype),
                endpoints=np.array([[0, 1], [0, 2], [0, 3], [0, 4]]), valid=np.ones((1, 5), bool),
                constraint_valid=np.ones((1, 4), bool), damping=1, iterations=1)
    data['velocity'][0, 0, 0] = 8
    result = pbd_directional_damping(**data)
    np.testing.assert_array_equal(result.velocity[0, :, 0], [4, 1, 1, 1, 1])
    np.testing.assert_array_equal(result.impulse, -1)
    np.testing.assert_array_equal(result.dissipation, 22)


def _reference(data, env, rounds):
    points, speed, weight, damping = (data[key][env].astype(float) for key in
                                      ('position', 'velocity', 'inv_mass', 'damping'))
    valid = data['valid'][env]
    weight[~valid] = 0
    speed[weight == 0] = 0
    pairs = data['endpoints']
    gradient = np.zeros((len(pairs), *points.shape))
    incidence = np.zeros((len(pairs), len(points)))
    for index, (left, right) in enumerate(pairs):
        if not (data['constraint_valid'][env, index] and valid[left] and valid[right]):
            continue
        offset = points[right] - points[left]
        if not np.any(offset) or not (weight[left] or weight[right]):
            continue
        gradient[index, right] = offset / np.linalg.norm(offset)
        gradient[index, left] = -gradient[index, right]
        if damping[index]:
            incidence[index, [left, right]] = 1
    degree = incidence.sum(axis=0) * (weight > 0)
    divisor = (incidence * degree).max(axis=1, initial=1)
    matrix = gradient.reshape(len(pairs), -1)
    inverse = np.diag(np.repeat(weight, 3))
    diagonal = np.diag(matrix @ inverse @ matrix.T)
    gain = np.divide(damping / divisor, diagonal, out=np.zeros(len(pairs)), where=diagonal > 0)
    initial = matrix @ speed.ravel()
    impulse = np.zeros(len(pairs))
    current = speed.flatten()
    for _ in range(rounds):
        step = gain * (matrix @ current)
        current -= inverse @ matrix.T @ step
        impulse += step
    reaction = (-matrix.T @ impulse).reshape(speed.shape)
    reaction[weight > 0] = 0
    mass = np.divide(1, weight, out=np.zeros_like(weight), where=weight > 0)[:, None]
    return initial, impulse, current.reshape(speed.shape), reaction, mass, speed


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rounds', [1, 2, 4])
def test_reference_shared_rounds(dtype, nenv, rounds):
    rng = np.random.default_rng(34)
    pairs = np.array([[0, 1], [2, 0], [0, 3], [1, 2], [3, 2], [4, 0], [1, 0]])
    shape = (nenv, len(pairs))
    data = dict(position=rng.normal(size=(nenv, 5, 3)).astype(dtype),
                velocity=rng.normal(size=(nenv, 5, 3)).astype(dtype),
                inv_mass=rng.uniform(0.5, 2, (nenv, 5)).astype(dtype), endpoints=pairs,
                valid=np.ones((nenv, 5), bool), constraint_valid=rng.random(shape) > 0.15,
                damping=rng.uniform(0.125, 1, shape).astype(dtype), iterations=rounds)
    data['inv_mass'][1::2, 0] = 0
    data['valid'][::3, 4] = False
    data['position'][::3, 4] = np.nan
    data['damping'][::4, 2] = 0
    data['constraint_valid'][0] = True
    for field in data.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    result = pbd_directional_damping(**data)
    for field in result:
        assert field.dtype == dtype
    for env in range(nenv):
        rate, impulse, final, support, mass, before = _reference(data, env, rounds)
        _reference_check(result.stretch_rate[env], rate, dtype)
        _reference_check(result.impulse[env], impulse, dtype)
        _reference_check(result.velocity[env], final, dtype)
        _reference_check(result.reaction_impulse[env], support, dtype)
        after = result.velocity[env].astype(float)
        np.testing.assert_array_equal(after[mass[:, 0] == 0], 0)
        momentum = mass * before
        _reference_check((mass * after + result.reaction_impulse[env]).sum(axis=0), momentum.sum(axis=0), dtype,
                         abs(momentum).sum(axis=0) + abs(support).sum(axis=0), rounds)
        energy = (mass * before**2).sum() / 2
        assert result.dissipation[env] >= 0
        for state in (final, after):
            remaining = (mass * state**2).sum() / 2
            _reference_check(result.dissipation[env], energy - remaining, dtype, energy + remaining, rounds)


def test_empty(dtype):
    data = _reference_pair(dtype)
    data.update(endpoints=np.empty((0, 2), int), constraint_valid=np.empty((1, 0), bool))
    result = pbd_directional_damping(**data)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    assert result.impulse.shape == result.stretch_rate.shape == (1, 0)
    np.testing.assert_array_equal(result.dissipation, 0)


@pytest.mark.parametrize('key,value', [('iterations', -1), ('iterations', True), ('damping', -0.1),
                                       ('damping', 1.1), ('damping', np.nan), ('endpoints', np.array([[0, 2]]))])
def test_invalid(dtype, key, value):
    data = _reference_pair(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        pbd_directional_damping(**data)


def _compiled(data, root):
    from neuron_sim.pbd.core.pbd_directional_damping import kernel
    tools = compiled.namespace()
    nenv, particles = data['valid'].shape
    pairs = data['endpoints']
    program = kernel.build((particles, pairs, data['iterations']))
    frame = SimpleNamespace(nenv=nenv, **data)
    frame.damping = np.broadcast_to(frame.damping, (nenv, len(pairs)))
    batches = []
    for index, args in enumerate(program.batches(frame)):
        folder = root / str(index)
        folder.mkdir(parents=True)
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        counts = tools['instruction_counts'](folder)
        assert counts and len(outputs) == len(program.output_names)
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    parts = dict(zip(program.output_names, zip(*batches, strict=True), strict=True))
    result = []
    for name in program.writes:
        if name not in parts:
            assert not len(pairs) and name in ('stretch_rate', 'impulse')
            result.append(np.empty((nenv, 0), np.float32))
            continue
        tiles = np.concatenate(parts[name])[:nenv, 0]
        if name in ('stretch_rate', 'impulse'):
            tiles = tiles[..., 0]
        elif name == 'dissipation':
            tiles = tiles[:, 0, 0]
        result.append(tiles)
    return kernel.DirectionalDamping(*result)


def _kernel_check(actual, expected):
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all()
        reference = target.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference))
        error = abs(value - reference)
        ratio = np.max(error / bound, initial=0.)
        assert ratio <= 1, (name, ratio)


@pytest.fixture(params=['nki', 'trn2'])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.pbd.core.pbd_directional_damping import kernel
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')

    def launch(data, label='frame'):
        expected = numpy_ref(**data)
        if request.param == 'nki':
            actual = kernel.pbd_directional_damping(**data)
        else:
            actual = _compiled(data, tmp_path / label)
        _kernel_check(actual, expected)
        fixed = ~data['valid'] | (data['inv_mass'] == 0)
        _bits(actual.velocity[fixed], expected.velocity[fixed])
        _bits(actual.reaction_impulse[~fixed], expected.reaction_impulse[~fixed])
        return actual

    return launch


def _bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _kernel_pair(nenv=1):
    position = np.zeros((nenv, 2, 3), np.float32)
    position[:, 1] = (3, 4, 0)
    return dict(position=position, velocity=position.copy(), inv_mass=np.tile(np.float32([1, .25]), (nenv, 1)),
                endpoints=np.array([[0, 1]]), valid=np.ones((nenv, 2), bool), constraint_valid=np.ones((nenv, 1), bool),
                damping=.5, iterations=2)


@pytest.mark.simulator
@pytest.mark.compiled
def test_support_and_free_component(run):
    from neuron_sim.pbd.core.pbd_directional_damping import kernel
    data = _kernel_pair()
    data['inv_mass'][0, 0] = 0
    data['velocity'][0, 0] = (9, 2, 7)
    data['velocity'][0, 1, 2] = 6
    actual = run(data)
    expected = kernel.DirectionalDamping(*(np.asarray(value, np.float32) for value in (
        [[5]], [[15]], [[[0, 0, 0], [.75, 1, 6]]], [[[9, 12, 0], [0, 0, 0]]], [46.875])))
    _kernel_check(actual, expected)
    _bits(actual.velocity[:, 1, 2], data['velocity'][:, 1, 2])


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_no_response(run):
    data = _kernel_pair(7)
    data['velocity'][0, 1] = (-4, 3, 2)
    data['velocity'][0, 0, 2] = -0.
    data['position'][1] = 0
    data['inv_mass'][2] = 0
    data['constraint_valid'][3] = False
    data['valid'][4, 1] = False
    for name in ('position', 'velocity', 'inv_mass'):
        data[name][4, 1] = np.nan
    data['damping'] = np.float32([[1], [1], [1], [np.nan], [np.nan], [0], [1]])
    data['velocity'][6] = (1, -2, 3)
    actual = run(data)
    expected = numpy_ref(**data)
    for value, target in zip(actual[1:], expected[1:], strict=True):
        _bits(value, target)
    _bits(actual.stretch_rate[[0, 1, 2, 3, 4, 6]], np.zeros((6, 1), np.float32))


@pytest.mark.simulator
@pytest.mark.compiled
def test_changed_direction(run):
    data = _kernel_pair()
    previous = run(data)
    data['position'][0, 1] = (0, -2, 0)
    current = run(data, 'rotated')
    assert current.stretch_rate.item() < 0 < previous.stretch_rate.item()
    _bits(current.velocity[..., 0], data['velocity'][..., 0])
    with pytest.raises(AssertionError, match='velocity'):
        _kernel_check(current._replace(velocity=previous.velocity), numpy_ref(**data))


@pytest.mark.simulator
@pytest.mark.compiled
def test_full_star(run):
    points = np.zeros((1, 5, 3), np.float32)
    points[0, :, 0] = np.arange(5)
    speed = np.zeros_like(points)
    speed[0, 0, 0] = 8
    data = dict(position=points, velocity=speed, inv_mass=np.ones((1, 5), np.float32),
                endpoints=np.array([[0, 1], [2, 0], [0, 3], [4, 0]]), valid=np.ones((1, 5), bool),
                constraint_valid=np.ones((1, 4), bool), damping=1, iterations=1)
    actual = run(data)
    assert actual.dissipation.item() > 0
    _bits(actual.velocity[..., 1:], speed[..., 1:])
    _kernel_check(actual, numpy_ref(**data)._replace(velocity=np.float32([[[4, 0, 0]] + [[1, 0, 0]] * 4]),
                                              impulse=np.full((1, 4), -1, np.float32), dissipation=np.float32([22])))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('rounds', [0, 4])
def test_kernel_shared_rounds(run, rounds):
    rng = np.random.default_rng(134)
    pairs = np.array([[0, 1], [2, 0], [0, 3], [1, 3], [4, 0], [4, 2], [3, 3]])
    shape = (129, 5)
    edges = (129, len(pairs))
    data = dict(position=rng.normal(size=(*shape, 3)).astype(np.float32),
                velocity=rng.normal(size=(*shape, 3)).astype(np.float32),
                inv_mass=rng.uniform(.25, 2, shape).astype(np.float32), endpoints=pairs,
                valid=np.ones(shape, bool), constraint_valid=rng.random(edges) > .1,
                damping=rng.uniform(.1, 1, edges).astype(np.float32), iterations=rounds)
    data['inv_mass'][::2, 4] = 0
    data['valid'][1::3, 1] = False
    data['damping'][::4, 2] = 0
    data['constraint_valid'][-1] = True
    for field in data.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    actual = run(data)
    expected = numpy_ref(**data)
    inactive = ~data['constraint_valid'] | (data['damping'] == 0)
    inactive[:, -1] = True
    _bits(actual.impulse[inactive], expected.impulse[inactive])
    if not rounds:
        for value, target in zip(actual[1:], expected[1:], strict=True):
            _bits(value, target)
    else:
        assert actual.dissipation.min() >= 0
        assert actual.reaction_impulse[-1, 4].any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_edges(run):
    data = _kernel_pair()
    data.update(endpoints=np.empty((0, 2), int), constraint_valid=np.empty((1, 0), bool))
    actual = run(data)
    _bits(actual.velocity, data['velocity'])
