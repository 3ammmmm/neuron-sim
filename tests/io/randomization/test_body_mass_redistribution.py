from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.io.randomization.body_mass_redistribution.reference import body_mass_redistribution
from neuron_sim.io.randomization.body_mass_redistribution.reference import body_mass_redistribution as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1):
    mass = np.array([2, 1, 2, 1, 2, 1, 2, 1, 2], dtype=dtype)
    positions = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1],
                          [-2, -4, 3], [-1, -2, 3], [1, 2, 3], [2, 4, 3]], dtype=dtype)
    tensor = np.array([[3, .25, -.5], [.25, 4, .125], [-.5, .125, 4]], dtype=dtype)
    delta = np.random.default_rng(89).uniform(-2, 2, (nenv, len(mass))).astype(dtype)
    return dict(body_mass=mass, body_ipos=positions, body_inertia=mass[:, None, None] * tensor,
                group=np.repeat([0, 1], [5, 4]), mass_delta=delta, preserve_com=True,
                lower=np.full_like(delta, .25), upper=np.full_like(delta, 2.5))


def _enumerate(mass, positions, candidate, lower, upper):
    """Solve every face in absolute mass coordinates, without an active-set walk."""
    matrix = np.vstack([np.ones(len(mass)), positions.T])
    rhs = matrix @ mass
    best = np.full(len(candidate), np.inf)
    answer = np.full_like(candidate, np.nan)
    for state in product((-1, 0, 1), repeat=len(mass)):
        state = np.array(state)
        free = state == 0
        trial = np.where(state == -1, lower, np.where(free, candidate, upper))
        if free.any():
            error = rhs[:, None] - matrix @ trial.T
            trial[:, free] += np.linalg.lstsq(matrix[:, free], error, rcond=None)[0].T
        feasible = (abs(trial @ matrix.T - rhs) <= 1e-12).all(axis=1)
        feasible &= ((trial >= lower - 1e-12) & (trial <= upper + 1e-12)).all(axis=1)
        cost = np.sum((trial - candidate)**2, axis=1)
        better = feasible & (cost < best)
        best[better] = cost[better]
        answer[better] = trial[better]
    return answer


def _reference_check(data):
    result, bad = body_mass_redistribution(**data)
    dtype = data['body_mass'].dtype
    mass, positions, delta, lower, upper, inertia = (
        data[key].astype(np.float64) for key in
        ('body_mass', 'body_ipos', 'mass_delta', 'lower', 'upper', 'body_inertia'))
    expected = np.empty_like(delta)
    preserve = np.asarray(data['preserve_com'])
    axes = np.broadcast_to(preserve[:, None] if preserve.ndim == 1 else preserve, (2, 3))
    moments = []
    for index, mask in enumerate(axes):
        members = data['group'] == index
        coords = positions[members][:, mask]
        base = mass[members]
        expected[:, members] = _enumerate(base, coords, base + delta[:, members],
                                          lower[:, members], upper[:, members])
        matrix = np.column_stack((np.ones(len(base)), coords))
        moments.append((members, matrix))
    rejected = ~np.isfinite(expected).all(axis=1)
    np.testing.assert_array_equal(bad, rejected, strict=True)
    expected[rejected] = mass
    actual = result['body_mass'].astype(np.float64)
    assert result['body_mass'].dtype == result['body_inertia'].dtype == dtype
    assert ((actual >= lower) & (actual <= upper))[~bad].all()
    fixed = (lower == upper) & ~bad[:, None]
    np.testing.assert_array_equal(actual[fixed], lower[fixed])
    limit = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12
    ratios = []
    for members, matrix in moments:
        residual = (actual[:, members] - mass[members]) @ matrix
        scale = (expected[:, members] + mass[members]) @ abs(matrix)
        ratios.append(np.max(abs(residual) / (limit * (scale + 1))))
    tensor = inertia * (expected / mass)[:, :, None, None]
    for name, target in [('body_mass', expected), ('body_inertia', tensor)]:
        ratios.append(np.max(abs(result[name] - target) / (limit * (abs(target) + 1))))
    assert np.all(np.array(ratios) <= 1), ratios
    return result, bad


@pytest.mark.parametrize('preserve', [True, False, [True, False], [[False, True, True], [True, False, False]]])
def test_enumerated_projection(dtype, preserve):
    data = _reference_case(dtype, 129)
    data['preserve_com'] = preserve
    result, bad = _reference_check(data)
    assert not bad.any()
    assert (result['body_mass'] == data['lower']).any()
    assert (result['body_mass'] == data['upper']).any()


def test_fixed_and_excluded_baseline(dtype):
    data = _reference_case(dtype, 7)
    data['lower'][:, 0] = data['upper'][:, 0] = 1.5
    data['lower'][:, 6] = data['upper'][:, 6] = 2
    data['lower'][1, 4] = 2.25
    data['upper'][2, 5:] = 1
    data['lower'][3] = data['upper'][3] = data['body_mass']
    data['upper'][4, 1] = .75
    result, bad = _reference_check(data)
    np.testing.assert_array_equal(bad, [False, True, True, False, False, False, False])
    bound = 16 * np.finfo(dtype).eps
    np.testing.assert_allclose(result['body_mass'][0, :5], [1.5, .5, 2.5, 1.5, 2], atol=bound, rtol=bound)


def test_symmetric_moments(dtype):
    data = _reference_case(dtype)
    data['mass_delta'][:] = [1, -1, 0, 0, 1, 0, 0, 0, 0]
    result, bad = _reference_check(data)
    assert not bad.any()
    assert not np.array_equal(body_mass_redistribution(**(data | {'preserve_com': False}))[0]['body_mass'],
                              result['body_mass'])


def test_spatial_faces(dtype):
    data = _reference_case(dtype, 129)
    data['group'] = np.repeat([0, 1], [6, 3])
    data['body_ipos'][:6] = [[1, 1, 0], [0, 1, 1], [1, 0, 1], [0, 0, 0], [-1, 1, 0], [0, 0, -1]]
    rng = np.random.default_rng(190)
    data['lower'][:, :6] = rng.uniform(0, 1.25, (129, 6))
    data['upper'][:, :6] = data['lower'][:, :6] + rng.uniform(.5, 3, (129, 6))
    _, bad = _reference_check(data)
    assert bad.any() and not bad.all()


def test_permutation_and_replay(dtype):
    data = _reference_case(dtype, 7)
    data['preserve_com'] = np.array([False, True])
    data['lower'][2, 7] = 3
    original, bad = body_mass_redistribution(**data)
    bodies = [7, 1, 3, 8, 2, 0, 5, 4, 6]
    rows = [2, 5, 0, 4, 1, 3, 6]
    for key in ('body_mass', 'body_ipos', 'body_inertia'):
        data[key] = data[key][bodies]
    for key in ('mass_delta', 'lower', 'upper'):
        data[key] = data[key][rows][:, bodies]
    data['group'] = 1 - data['group'][bodies]
    data['preserve_com'] = data['preserve_com'][::-1]
    reordered, failed = body_mass_redistribution(**data)
    np.testing.assert_array_equal(failed, bad[rows])
    for key, value in reordered.items():
        bound = 16 * np.finfo(dtype).eps
        np.testing.assert_allclose(value, original[key][rows][:, bodies], atol=bound, rtol=bound)


def test_reference_transaction(dtype):
    data = _reference_case(dtype, 7)
    current, _ = body_mass_redistribution(**data)
    data['mass_delta'] *= -1
    data['mass_delta'][1, 8] = np.nan
    data['upper'][2, 5:] = 1
    data['lower'][3, 4] = 2.25
    data['upper'][4, 0] = np.inf
    data['lower'][5, 3] = -1
    selected = np.array([True, True, True, True, False, True, False])
    for value in (*current.values(), *data.values()):
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result, bad = body_mass_redistribution(**data, current=current, selected=selected)
    np.testing.assert_array_equal(bad, [False, True, True, True, False, True, False])
    fresh, _ = body_mass_redistribution(**data)
    for key, value in result.items():
        assert value[1:].tobytes() == current[key][1:].tobytes()
        assert not np.shares_memory(value, current[key])
        np.testing.assert_array_equal(value[0], fresh[key][0])
        assert not np.array_equal(value[0], current[key][0])


def test_zero_mass_and_principal_inertia(dtype):
    data = _reference_case(dtype)
    data['body_mass'][0] = 0
    data['body_inertia'] = np.repeat(data['body_mass'][:, None], 3, axis=1)
    data['lower'] = np.zeros(9, dtype=dtype)
    data['upper'] = data['upper'][0]
    data['preserve_com'] = False
    result, bad = body_mass_redistribution(**data)
    assert not bad.any() and result['body_mass'][0, 0] == 0
    np.testing.assert_array_equal(result['body_inertia'], np.repeat(result['body_mass'][..., None], 3, axis=2))
    data['lower'][0] = .5
    failed, bad = body_mass_redistribution(**data)
    assert bad.all()
    np.testing.assert_array_equal(failed['body_mass'][0], data['body_mass'])


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def backend(request):
    if request.param == 'trn2':
        return compiled.namespace()
    return None


def _launch(backend, inputs):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.io.randomization.body_mass_redistribution import kernel as device

    model, data = device.bind(**inputs)
    kernel = device.build(model)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if backend is None:
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, data, device.BINDING.segment)
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('body_mass_redistribution', 'kernel')
        assert info['instructions']['DMA'] == 14 * ((data.nenv + 127) // 128)
        return result.body_mass, result.body_inertia, result.bad
    batches = []
    for args in kernel.batches(data):
        path, output = backend['compile_trn2'](kernel.function, *args, simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        counts = backend['instruction_counts'](str(Path(path).parent))
        assert counts['TENSOR_REDUCE'] and counts['COPY_PREDICATED'] and counts['RECIPROCAL']
        batches.append(output)
    mass, inertia, bad = (np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
                          for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True))
    assert bad.dtype == np.int32 and np.isin(bad, [0, 1]).all()
    return mass, inertia, bad.astype(bool)


def _kernel_case(count, groups, positions, preserve, seed=189):
    size = len(groups)
    mass = np.full(size, 1.5, 'f')
    tensor = np.array([[2, .25, -.125], [.25, 3, .5], [-.125, .5, 3]], 'f')
    delta = np.random.default_rng(seed).uniform(-2, 2, (count, size)).astype('f')
    return dict(body_mass=mass, body_ipos=np.array(positions, 'f'), body_inertia=mass[:, None, None] * tensor,
                group=np.array(groups), mass_delta=delta, lower=np.full_like(delta, .25),
                upper=np.full_like(delta, 2.5), preserve_com=preserve)


def _kernel_check(backend, inputs):
    expected, rejected = reference(**inputs)
    mass, inertia, bad = _launch(backend, inputs)
    np.testing.assert_array_equal(bad, rejected, strict=True)
    keep = bad | ~inputs.get('selected', np.ones_like(bad))
    for name, actual in (('body_mass', mass), ('body_inertia', inertia)):
        value = expected[name]
        assert actual.dtype == np.float32 and actual.shape == value.shape
        ratio = abs(actual.astype('d') - value) / (16 * np.finfo('f').eps * (1 + abs(value.astype('d'))))
        assert ratio.max() <= 1
        assert actual[keep].tobytes() == value[keep].tobytes()
    fixed = (inputs['lower'] == inputs['upper']) & ~keep[:, None]
    assert mass[fixed].tobytes() == expected['body_mass'][fixed].tobytes()
    return mass, bad


@pytest.mark.simulator
@pytest.mark.compiled
def test_spatial_tail(backend):
    inputs = _kernel_case(129, [0, 1, 0, 0, 0, 0], [[-1, 0, 0], [3, 4, 5], [1, 0, 0], [0, -1, 0],
                                                    [0, 1, 0], [0, 0, 1]], True)
    inputs['lower'][::9, 1] = 2
    inputs['mass_delta'][-1] = [1, 1, 1, -1, -1, 1]
    mass, bad = _kernel_check(backend, inputs)
    np.testing.assert_array_equal(bad, np.arange(129) % 9 == 0)
    eps = 16 * np.finfo('f').eps
    np.testing.assert_allclose(mass[:, 5], 1.5, atol=eps, rtol=eps)
    np.testing.assert_allclose(mass[-1], [2.5, 1.5, 2.5, .5, .5, 1.5], atol=eps, rtol=eps)


@pytest.mark.simulator
@pytest.mark.compiled
def test_redundant_axes(backend):
    inputs = _kernel_case(7, [0] * 4, [[-2, -4, 1], [-1, -2, 1], [1, 2, 1], [2, 4, 1]], True)
    inputs['mass_delta'][0] = [-3, 4, 2, -3]
    mass, bad = _kernel_check(backend, inputs)
    assert not bad.any() and (mass == 2.5).any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_excluded_baseline(backend):
    inputs = _kernel_case(7, [0] * 4, [[-1, 0, 0], [1, 0, 1], [0, -1, 1], [0, 1, 0]], [[True, True, False]])
    inputs['lower'][:, 0] = inputs['upper'][:, 0] = 2
    inputs['upper'][1, 1] = 1
    inputs['lower'][2, 3] = 1.25
    inputs['lower'][3] = inputs['upper'][3] = inputs['body_mass']
    mass, bad = _kernel_check(backend, inputs)
    np.testing.assert_array_equal(bad, [False, True, True, False, False, False, False])
    eps = 16 * np.finfo('f').eps
    np.testing.assert_allclose(mass[0], [2, 2, 1, 1], atol=eps, rtol=eps)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_transaction(backend):
    inputs = _kernel_case(9, [1, 0, 1, 0], np.eye(4, 3), [False, False])
    inputs['selected'] = np.array([True] * 7 + [False, False])
    inputs['current'] = {name: np.full((9, *inputs[name].shape), -7.25, 'f') for name in ('body_mass', 'body_inertia')}
    inputs['mass_delta'][1, 2] = np.nan
    inputs['upper'][2, 1] = np.inf
    inputs['lower'][3, 0] = -1
    inputs['upper'][4, ::2] = .75
    inputs['lower'][5, 2] = 3
    inputs['upper'][7] = 0
    mass, bad = _kernel_check(backend, inputs)
    np.testing.assert_array_equal(bad, [False, True, True, True, True, True, False, False, False])
    assert (mass[[0, 6]] > 0).all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_zero_principal(backend):
    inputs = _kernel_case(3, [0, 0, 0], np.eye(3), False)
    inputs['body_mass'][:] = [0, 1, 2]
    inputs['body_inertia'] = np.repeat(inputs['body_mass'][:, None], 3, axis=1)
    inputs['lower'][::2, 0] = 0
    inputs['upper'] = inputs['upper'][0]
    mass, bad = _kernel_check(backend, inputs)
    np.testing.assert_array_equal(bad, [False, True, False])
    np.testing.assert_array_equal(mass[:, 0], 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_one_active_bound(backend):
    inputs = _kernel_case(1, [0, 0, 0], np.eye(3), False)
    inputs['mass_delta'][:] = [-4, 1, 1]
    inputs['lower'] = inputs['lower'][0]
    mass, bad = _kernel_check(backend, inputs)
    assert not bad.any()
    np.testing.assert_array_equal(mass[0], [.25, 2.125, 2.125])
