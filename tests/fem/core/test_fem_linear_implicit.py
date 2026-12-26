"""Fixed-round NKI and trn2 instruction simulation against the reference."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_linear_implicit.reference import fem_linear_action, fem_linear_implicit
from tests.support import compiled


def _kernel_case(count, single):
    reference = np.array([[0, 0, 0], [1, .25, 0], [0, 1, .25], [.25, 0, 1], [0, .25, -1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    if single:
        reference, tets = reference[:4], tets[:1]
    rng = np.random.default_rng(130 + count)
    shape = (count, *reference.shape)

    def vector(scale):
        return rng.normal(0, scale, shape).astype(np.float32)

    fixed = rng.random(shape) < .2
    fixed[:, 0, 1] = True
    fixed[:, 1, 0] = False
    valid = np.ones((count, len(tets)), bool)
    valid[1::3, -1] = False
    data = dict(position=reference + vector(.035), velocity=vector(.2), external_force=vector(.6),
                mass=rng.uniform(.4, 1.8, shape[:2]).astype(np.float32),
                dt=rng.uniform(.15, .4, count).astype(np.float32),
                lame_lambda=np.array([3, 1.5], np.float32)[:len(tets)],
                lame_mu=np.array([2, 3], np.float32)[:len(tets)],
                fixed=fixed, valid=valid, prescribed_velocity=vector(.4))
    return reference, tets, data, vector(.7)


def _run(level, kernel, data, direction, folder):
    from neuron_sim.fem.core.fem_linear_implicit import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    assert 0 < kernel.sbuf_peak <= CAPACITY
    if level == 'nki':
        return kernel.run(**data, direction=direction)
    compiler = compiled.namespace()
    frame = kernel.inputs(**data, direction=direction)
    results = []
    for index, args in enumerate(kernel.batches(frame)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](
            kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True,
        )
        counts = compiler['instruction_counts'](artifacts)
        size = Path(neff).stat().st_size
        assert size > 0 and counts['TENSOR_TENSOR'] > 0
        results.append(kernel.unpack(outputs, min(128, frame.nenv - index * 128)))
    assert len(results) == (frame.nenv + 127) // 128
    return fem.Result(*(np.concatenate(parts) for parts in zip(*results, strict=True)))


def _kernel_check(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    reference = expected.astype(np.float64)
    ratio = abs(actual - reference) / ((1 + abs(reference)) * 16 * np.finfo(np.float32).eps)
    peak = float(ratio.max(initial=0))
    assert peak <= 1, peak
    return peak


def _verify(result, reference, tets, data, direction, rounds):
    from neuron_sim.fem.core.fem_linear_implicit import kernel as fem

    action = fem_linear_action(reference, tets, direction, data['lame_lambda'], data['lame_mu'],
                               data['mass'], data['dt'], data['valid'])
    step = fem_linear_implicit(reference, tets, **data, iterations=rounds)
    expected = fem.Result(action, *step)
    {name: _kernel_check(getattr(result, name), getattr(expected, name)) for name in expected._fields}
    fixed = data['fixed']
    inactive = ~fixed & (data['mass'] == 0)[..., None]
    constrained = fixed | inactive
    np.testing.assert_array_equal(result.velocity[fixed], data['prescribed_velocity'][fixed])
    np.testing.assert_array_equal(result.velocity[inactive], data['velocity'][inactive])
    np.testing.assert_array_equal(result.position[inactive], data['position'][inactive])
    for name in ('rhs', 'residual', 'position', 'delta_velocity'):
        np.testing.assert_array_equal(getattr(result, name)[constrained], getattr(expected, name)[constrained])
    mask = np.broadcast_to(constrained[:, None], step.iterates.shape)
    np.testing.assert_array_equal(result.iterates[mask], step.iterates[mask])
    if rounds:
        np.testing.assert_array_equal(result.iterates[:, -1], result.delta_velocity)
    silent = ~step.rhs.any(axis=(1, 2))
    for actual, wanted in zip(result[1:], step, strict=True):
        np.testing.assert_array_equal(actual[silent], wanted[silent])
    return step


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count', 'rounds'), [
    ('support', 1, 2), ('zero_round', 7, 0), ('mixed', 129, 4), ('translation', 1, 3), ('reload', 7, 1),
])
def test_step(level, case, count, rounds, tmp_path, monkeypatch):
    from neuron_sim.fem.core.fem_linear_implicit import kernel as fem

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    reference, tets, data, direction = _kernel_case(count, case == 'support')
    if case == 'support':
        data['position'][:] = reference
        data['velocity'].fill(0)
        data['external_force'].fill(0)
        data['fixed'].fill(True)
        data['fixed'][:, 1, 0] = False
        data['prescribed_velocity'].fill(0)
        data['prescribed_velocity'][:, 0, 0] = 1
    elif case == 'translation':
        data['position'][:] = reference + .25
        data['velocity'][:] = [.5, -.25, 1]
        data['external_force'].fill(0)
        data['fixed'].fill(False)
    elif case == 'mixed':
        data['mass'][::5, 2] = 0
        data['mass'][2] = 0
        data['fixed'][3] = True
        data['valid'][4] = False
        data['external_force'][-1, 1, 0] += 2
    kernel = fem.build(reference, tets, rounds)
    result = _run(level, kernel, data, direction, tmp_path / 'first')
    step = _verify(result, reference, tets, data, direction, rounds)
    if case == 'support':
        assert abs(result.velocity[0, 1, 0]) > 1e-3
    elif case == 'translation':
        assert not result.rhs.any() and not result.iterates.any()
    elif case == 'mixed':
        assert step.residual[-1].any()
        with pytest.raises(AssertionError):
            _kernel_check(result.iterates[:, -2], step.delta_velocity)
    elif case == 'reload':
        data['external_force'][-1, 1, 0] += 3
        changed = _run(level, kernel, data, direction, tmp_path / 'second')
        _verify(changed, reference, tets, data, direction, rounds)
        for first, second in zip(result, changed, strict=True):
            np.testing.assert_array_equal(first[:-1], second[:-1])
        assert changed.velocity[-1, 1, 0] != result.velocity[-1, 1, 0]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, shared=True):
    reference = np.array([[0, 0, 0], [1, .25, 0], [0, 1, .25], [.25, 0, 1], [0, .25, -1]], dtype)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    if not shared:
        reference, tets = reference[:4], tets[:1]
    shape = (count, *reference.shape)
    rng = np.random.default_rng(330)
    fixed = rng.random(shape) < .2
    fixed[:, 0, 1] = True
    fixed[:, 1, 0] = False
    valid = np.ones((count, len(tets)), bool)
    valid[1::3, -1] = False
    return dict(
        reference=reference, tets=tets, position=(reference + rng.normal(0, .035, shape)).astype(dtype),
        velocity=rng.normal(0, .2, shape).astype(dtype), external_force=rng.normal(0, .6, shape).astype(dtype),
        lame_lambda=np.array([3, 1.5], dtype)[:len(tets)], lame_mu=np.array([2, 3], dtype)[:len(tets)],
        mass=rng.uniform(.4, 1.8, shape[:2]).astype(dtype), dt=rng.uniform(.15, .4, count).astype(dtype),
        fixed=fixed, prescribed_velocity=rng.normal(0, .4, shape).astype(dtype), valid=valid,
    )


def _dense(data, env):
    reference = data['reference'].astype(float)
    stiffness = np.zeros((reference.size, reference.size))
    for elem, nodes in enumerate(data['tets']):
        if not data['valid'][env, elem]:
            continue
        affine = np.column_stack((np.ones(4), reference[nodes]))
        gradients = np.linalg.inv(affine)[1:].T
        volume = abs(np.linalg.det(affine)) / 6
        lam = float(data['lame_lambda'][elem])
        shear = float(data['lame_mu'][elem])
        for row, left in zip(nodes, gradients, strict=True):
            for col, right in zip(nodes, gradients, strict=True):
                block = lam * np.outer(left, right) + shear * (np.outer(right, left) + (left @ right) * np.eye(3))
                stiffness[3 * row:3 * row + 3, 3 * col:3 * col + 3] += volume * block
    inertia = np.diag(np.repeat(data['mass'][env].astype(float), 3))
    return stiffness, inertia + float(data['dt'][env]) ** 2 * stiffness


def _check(actual, expected, scale=None, rounds=1):
    assert actual.shape == expected.shape
    factor = 16 if actual.dtype == np.float32 else 128
    limit = factor * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale)) * rounds
    ratio = np.max(abs(actual.astype(float) - expected) / limit)
    assert ratio <= 1, ratio
    return ratio


def _action(data, direction):
    return fem_linear_action(data['reference'], data['tets'], direction, data['lame_lambda'], data['lame_mu'],
                             data['mass'], data['dt'], data['valid'])


@pytest.mark.parametrize('shared', [False, True])
def test_operator(dtype, shared):
    data = _case(dtype, 7, shared)
    direction = data['velocity']
    actual = _action(data, direction)
    assert actual.dtype == dtype
    for env, vector in enumerate(direction):
        _, matrix = _dense(data, env)
        _check(actual[env].ravel(), matrix @ vector.ravel(), abs(matrix) @ abs(vector.ravel()))


def _cg(matrix, rhs, rounds):
    point = np.zeros_like(rhs)
    residual = search = rhs
    for _ in range(rounds):
        product = matrix @ search
        norm = residual @ residual
        if norm:
            step = norm / (search @ product)
            point = point + step * search
            residual = residual - step * product
            search = residual + (residual @ residual / norm) * search
        yield point


@pytest.mark.parametrize(('count', 'shared', 'rounds'), [(1, False, 0), (1, False, 2), (7, True, 1), (129, True, 4)])
def test_dense_step(dtype, count, shared, rounds):
    data = _case(dtype, count, shared)
    before = {key: value.copy() for key, value in data.items()}
    result = fem_linear_implicit(**data, iterations=rounds)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    assert all(field.dtype == dtype for field in result)
    assert result.iterates.shape == (count, rounds, *data['reference'].shape)
    fixed = data['fixed']
    np.testing.assert_array_equal(result.velocity[fixed], data['prescribed_velocity'][fixed])
    assert not result.rhs[fixed].any() and not result.residual[fixed].any()
    free_delta = np.where(fixed, 0, result.delta_velocity)
    np.testing.assert_array_equal(result.residual, np.where(fixed, 0, result.rhs - _action(data, free_delta)))
    for env in range(count):
        stiffness, matrix = _dense(data, env)
        step = float(data['dt'][env])
        fields = ('position', 'velocity', 'external_force', 'prescribed_velocity')
        position, velocity, load, target = (data[key][env].astype(float).ravel() for key in fields)
        free = ~fixed[env].ravel()
        delta = np.where(free, 0, target - velocity)
        displacement = position - data['reference'].astype(float).ravel()
        full_rhs = step * (load - stiffness @ displacement) - step**2 * (stiffness @ velocity)
        rhs = (full_rhs - matrix @ delta)[free]
        reduced = matrix[np.ix_(free, free)]
        _check(result.rhs[env].ravel()[free], rhs)
        for index, point in enumerate(_cg(reduced, rhs, rounds)):
            delta[free] = point
            _check(result.iterates[env, index].ravel(), delta)
        _check(result.delta_velocity[env].ravel(), delta)
        residual = rhs - reduced @ delta[free]
        scale = abs(rhs) + abs(reduced) @ abs(delta[free])
        _check(result.residual[env].ravel()[free], residual, scale, max(1, rounds))
        _check(result.velocity[env].ravel(), velocity + delta)
        _check(result.position[env].ravel(), position + step * (velocity + delta))
        exact = np.linalg.solve(reduced, rhs)
        _check(reduced @ exact, rhs)
        if rounds == 1:
            assert np.linalg.norm(delta[free] - exact) > 1e-4
            assert np.linalg.norm(residual) > 1e-4


def test_prescribed_elimination(dtype):
    data = _case(dtype, shared=False)
    data['position'][:] = data['reference']
    data['external_force'].fill(0)
    data['velocity'].fill(0)
    data['fixed'].fill(True)
    data['fixed'][0, 1, 0] = False
    data['prescribed_velocity'].fill(0)
    data['prescribed_velocity'][0, 0, 0] = 1
    result = fem_linear_implicit(**data, iterations=3)
    _, matrix = _dense(data, 0)
    expected = -matrix[3, 0] / matrix[3, 3]
    assert abs(expected) > 1e-3
    _check(result.iterates[0, :, 1, 0], np.full(3, expected))
    _check(result.velocity[0, 1, :1], np.array([expected]))


@pytest.mark.parametrize('mode', ['translation', 'fixed', 'massless', 'unloaded'])
def test_no_response(dtype, mode):
    data = _case(dtype, 7)
    data['fixed'].fill(mode == 'fixed')
    data['prescribed_velocity'].fill(0)
    if mode == 'massless':
        data['mass'].fill(0)
    elif mode != 'fixed':
        data['external_force'].fill(0)
        data['position'][:] = data['reference'] + .25
        data['velocity'][:] = [.5, -.25, 1] if mode == 'translation' else 0
    with np.errstate(all='raise'):
        result = fem_linear_implicit(**data, iterations=5)
    assert not result.rhs.any() and not result.residual.any()
    speed = np.zeros_like(data['velocity']) if mode == 'fixed' else data['velocity']
    position = data['position'].copy()
    if mode == 'translation':
        position += data['dt'][:, None, None] * speed
    np.testing.assert_array_equal(result.position, position)
    np.testing.assert_array_equal(result.velocity, speed)
    expected = np.broadcast_to((speed - data['velocity'])[:, None], result.iterates.shape)
    np.testing.assert_array_equal(result.iterates, expected)


def test_mass_only_external_load(dtype):
    data = _case(dtype)
    data['valid'].fill(False)
    data['fixed'].fill(False)
    data['mass'].fill(2)
    result = fem_linear_implicit(**data, iterations=1)
    expected = data['dt'].astype(float)[:, None, None] * data['external_force'].astype(float) / 2
    _check(result.delta_velocity, expected)
    assert not result.residual.any()


def test_massless_neighbor(dtype):
    data = _case(dtype, shared=False)
    data['mass'][0, 0] = 0
    data['fixed'].fill(False)
    data['position'][:] = data['reference']
    data['velocity'][:, 1:] = 0
    data['external_force'][:, 1:] = 0
    result = fem_linear_implicit(**data, iterations=2)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    assert not result.iterates.any() and not result.residual.any()
