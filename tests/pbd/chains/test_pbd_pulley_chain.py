"""The same runtime pulley frames through NKI and compiled trn2 simulation.

Independent length derivatives, two-branch solutions and dense batch checks.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_pulley_chain.reference import PulleyChainStep, pbd_pulley_chain
from neuron_sim.pbd.chains.pbd_pulley_chain.reference import _geometry
from tests.support.chip_probe import resources

CASES = ('shared', 'repeated', 'slack', 'fixed', 'collapsed', 'release', 'disabled', 'prefix', 'mixed129', 'cancel')


def _scene(case):
    count = {'shared': 1, 'mixed129': 129}.get(case, 7)
    rng = np.random.default_rng(165)

    def tile(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    points = tile([[-0., 0, 0], [1, .25, -.5], [2, 1, 0], [.5, 1, 1]])
    data = dict(timestep=np.float32(.5), position=points,
                velocity=rng.uniform(-.2, .2, points.shape).astype(np.float32),
                acceleration=rng.uniform(-.3, .3, points.shape).astype(np.float32),
                inv_mass=tile([0, .75, 1.5, 1]), ratio=tile([[1, .5, 1.25], [.75, 1, .625]]),
                rest_length=tile([2, 1.5]), compliance=tile([.0625, .125]),
                paths=np.array([[0, 1, 2, 3], [2, 0, 3, 1]]), valid=tile([True] * 4, bool),
                constraint_valid=tile([True, True], bool), iterations=2)
    if case == 'repeated':
        data['paths'][:] = [[1, 0, 1, 2], [3, 1, 3, 1]]
        data['ratio'][:, 1, 1] = 0
    elif case == 'slack':
        data['rest_length'][:] = 20
    elif case == 'fixed':
        data['inv_mass'][:] = 0
        data['velocity'][:] = np.nan
        data['acceleration'][:] = np.inf
    elif case == 'collapsed':
        data['paths'][:] = [[2, 2, 3, 0], [1, 1, 1, 1]]
        data['compliance'][:] = 0
    elif case == 'cancel':
        points[:] = [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]]
        data['velocity'][:] = data['acceleration'][:] = 0
        data['inv_mass'][:] = [0, 1, 1, 0]
        data['paths'][:] = [[0, 1, 2, 3], [3, 2, 1, 0]]
        data['ratio'][:] = 1
        data['rest_length'][:] = 0
    elif case == 'release':
        points[:, 1] = [5, 0, 0]
        data['velocity'][:] = data['acceleration'][:] = 0
        data['paths'][:] = [0, 1, 1, 1]
        data['inv_mass'][:, 1] = 1
        data['rest_length'][:] = [4, 2]
        data['ratio'][:] = 1
        data['compliance'][:] = 0
    elif case == 'disabled':
        data['paths'][1] = [2, 0, 3, 0]
        data['valid'][::2, 1] = False
        points[::2, 1] = np.nan
        data['inv_mass'][::2, 1] = np.nan
        data['ratio'][::2, 0] = np.nan
        data['constraint_valid'][1::2, 1] = False
        data['compliance'][1::2, 1] = np.nan
    elif case in ('prefix', 'mixed129'):
        indices = np.arange(count)
        data['segment_count'] = (indices[:, None] + [1, 2]) % 4
        paths = data['paths'] = tile(data['paths'], np.int32)
        paths[1::2] = [[1, 3, 1, 0], [0, 2, 1, 2]]
        paths[np.arange(4) > data['segment_count'][..., None]] = -1
        data['ratio'][np.arange(3) >= data['segment_count'][..., None]] = np.nan
        data['rest_length'][::3, 0] = 15
        data['constraint_valid'][2::5, 1] = False
        data['inv_mass'][::4, 3] = 0
        points[-1, 2] = [2.5, -1, .25]
    return data


def _reference(data):
    if 'segment_count' not in data:
        return pbd_pulley_chain(**data)
    results = []
    for env, counts in enumerate(data['segment_count']):
        inputs = {key: value[env:env + 1].copy() if isinstance(value, np.ndarray) else value
                  for key, value in data.items() if key != 'segment_count'}
        paths = inputs['paths'] = inputs['paths'][0]
        for row, count in enumerate(counts):
            paths[row, count + 1:] = paths[row, count]
            inputs['ratio'][0, row, count:] = 0
            if not count:
                inputs['constraint_valid'][0, row] = False
        results.append(pbd_pulley_chain(**inputs))
    return PulleyChainStep(*(np.concatenate(parts) for parts in zip(*results, strict=True)))


def _check(actual, data, case):
    expected = _reference(data)
    first = _reference(dict(data, iterations=1)) if data['iterations'] == 2 else None
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == reference.dtype == np.float32 and result.shape == reference.shape
        target = reference.astype(np.float64)
        scale = np.abs(target) + 1
        if name in ('reaction', 'multiplier') and first is not None:
            initial = getattr(first, name).astype(np.float64)
            scale = 2 * (np.abs(initial) + np.abs(target - initial) + 1)
        error = np.abs(result - target)
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        assert (ratio <= 1).all(), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    assert (actual.multiplier <= 0).all()
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    for name in ('predicted_position', 'position', 'velocity'):
        assert getattr(actual, name)[stationary].tobytes() == getattr(expected, name)[stationary].tobytes()
    if case in ('fixed', 'slack', 'collapsed', 'disabled', 'prefix', 'mixed129', 'cancel'):
        inactive = expected.multiplier == 0
        for name in ('multiplier', 'reaction'):
            assert getattr(actual, name)[inactive].tobytes() == getattr(expected, name)[inactive].tobytes()
        if case in ('fixed', 'slack', 'cancel'):
            assert actual.position.tobytes() == actual.predicted_position.tobytes()
        if case == 'cancel':
            assert actual.velocity.tobytes() == expected.velocity.tobytes()
    if case == 'release':
        assert (first.multiplier[:, 0] < 0).all() and (expected.multiplier[:, 0] == 0).all()
    if 'segment_count' in data:
        tail = np.arange(data['ratio'].shape[-1]) >= data['segment_count'][..., None]
        assert not actual.segment_length[tail].any() and not actual.reaction[tail].any()


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.pbd.chains.pbd_pulley_chain import kernel as device

    leaf = device.build((4, 2, 3, 2))
    assert leaf.writes == PulleyChainStep._fields
    assert 0 < leaf.sbuf_peak <= device._conv.CAPACITY
    return leaf


def _run(kernel, case, launch):
    from neuron_sim.pbd.chains.pbd_pulley_chain import kernel as device

    data = _scene(case)
    model, frame = device.frame(**data)
    assert model == (4, 2, 3, 2)
    batches = [launch(kernel, args) for args in kernel.batches(frame)]
    assert len(batches) == (frame.nenv + 127) // 128
    fields = []
    for parts, shape in zip(zip(*batches, strict=True), [(4, 3)] * 3 + [(2,), (2, 3, 3), (2, 3)], strict=True):
        assert all(part.shape[:2] == (128, 1) for part in parts)
        fields.append(np.concatenate(parts).reshape(-1, *shape)[:frame.nenv])
    _check(PulleyChainStep(*fields), data, case)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(kernel, case):
    _run(kernel, case, lambda leaf, args: leaf.simulate_batch(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(kernel, case, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_pulley_chain import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_dump(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled, '_compile_bir_to_neff', with_dump)

    def launch(leaf, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= device._conv.CAPACITY
        return outputs

    _run(kernel, case, launch)


@pytest.mark.simulator
@pytest.mark.parametrize('rows,iterations', [(0, 2), (1, 0), (2, 2)])
def test_nki_entry(rows, iterations):
    from neuron_sim.pbd.chains.pbd_pulley_chain import kernel as device

    data = _scene('shared')
    data['iterations'] = iterations
    data['paths'] = data['paths'][:rows]
    for name in ('rest_length', 'compliance', 'constraint_valid', 'ratio'):
        data[name] = data[name][:, :rows]
    _check(device.pbd_pulley_chain(**data), data, 'entry')


@pytest.mark.simulator
def test_nki_wrong_gradient(monkeypatch):
    from neuron_sim.pbd.chains.pbd_pulley_chain import kernel as device

    gradient = device._gradient

    def reversed_gradient(cx, matches, load):
        result = gradient(cx, matches, load)
        cx.issue('neg', result, result)
        return result

    monkeypatch.setattr(device, '_gradient', reversed_gradient)
    data = _scene('repeated')
    actual = device.pbd_pulley_chain(**data)
    with pytest.raises(AssertionError, match='position'):
        _check(actual, data, 'repeated')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    peak = 0.
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == dtype and result.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + abs(reference))
        error = abs(result.astype(float) - reference) / bound
        assert np.all(error <= 1), (error.max(), np.unravel_index(error.argmax(), error.shape))
        peak = max(peak, error.max(initial=0))


@pytest.mark.parametrize('path', [[0, 1, 2, 3, 4], [0, 1, 2, 1, 3], [4, 2, 0, 2, 4]])
@pytest.mark.parametrize('factors', [[1, 1, 1, 1], [.25, 2, 0, 1.5]])
def test_gradient(dtype, path, factors):
    points = np.random.default_rng(65).normal(size=(5, 3)).astype(dtype)
    ratio = np.array(factors, dtype)
    value, gradient, _ = _geometry(points[None], np.array(path), ratio[None])

    def measure(coords):
        return math.fsum(float(factor) * math.dist(coords[start], coords[end])
                         for factor, start, end in zip(ratio, path[:-1], path[1:], strict=True))

    coords = points.astype(float)
    step = np.cbrt(np.finfo(float).eps)
    derivative = np.empty_like(coords)
    for index in np.ndindex(coords.shape):
        delta = np.zeros_like(coords)
        delta[index] = step
        derivative[index] = (measure(coords + delta) - measure(coords - delta)) / (2 * step)
    _reference_check([value], [np.array([measure(coords)])], dtype)
    if dtype == np.float64:
        np.testing.assert_allclose(gradient[0], derivative, rtol=0, atol=1e-9)
    else:
        _reference_check([gradient[0]], [derivative], dtype)


def _case(dtype, coords, masses, paths, factors, limits, compliance, iterations=1):
    position = np.array([coords], dtype)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.array([masses], dtype),
                ratio=np.array([factors], dtype), rest_length=np.array([limits], dtype),
                compliance=np.array([compliance], dtype), paths=np.asarray(paths, dtype=int),
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones((1, len(paths)), bool),
                iterations=iterations)


@pytest.mark.parametrize('left,right', [(1., 1.), (.5, 2.), (3., .25), (0., 1.)])
@pytest.mark.parametrize('excess,soft,rounds', [(-1., 0., 2), (1., 0., 1), (1., .375, 4)])
def test_two_branches(dtype, left, right, excess, soft, rounds):
    coords = [[-3, 0, 0], [-0., 0, 0], [0, 4, 0]]
    data = _case(dtype, coords, [.5, 0, 2], [[0, 1, 2]], [[left, right]],
                 [3 * left + 4 * right - excess], [soft], rounds)
    actual = pbd_pulley_chain(**data)
    tension = max(excess, 0.) / (.5 * left**2 + 2 * right**2 + 4 * soft)
    predicted = np.array([coords], float)
    final = predicted.copy()
    final[0, 0, 0] += .5 * left * tension
    final[0, 2, 1] -= 2 * right * tension
    reaction = 4 * tension * np.array([[[[left, 0, 0], [0, right, 0]]]])
    lengths = np.array([[[-final[0, 0, 0], final[0, 2, 1]]]])
    _reference_check(actual, (predicted, final, 2 * (final - predicted), np.array([[-tension]]), reaction, lengths),
                     dtype)
    assert actual.position[:, 1].tobytes() == data['position'][:, 1].tobytes()
    if excess < 0:
        assert actual.position.tobytes() == data['position'].tobytes()
        assert not actual.multiplier.any() and not actual.reaction.any()


def test_release_after_second_row(dtype):
    data = _case(dtype, [[0, 0, 0], [5, 0, 0]], [0, 1], [[0, 1], [0, 1]], [[1], [1]], [4, 2], [0, 0], 2)
    actual = pbd_pulley_chain(**data)
    np.testing.assert_array_equal(actual.multiplier, [[0, -3]])
    np.testing.assert_array_equal(actual.reaction[..., 0], [[[0], [12]]])
    np.testing.assert_array_equal(actual.segment_length, [[[2], [2]]])
    np.testing.assert_array_equal(actual.velocity, [[[0, 0, 0], [-6, 0, 0]]])


@pytest.mark.parametrize('masses', [[0, 0, 0], [0, 1, 0]])
def test_zero_response(dtype, masses):
    data = _case(dtype, [[-2, 0, 0], [-0., 0, 0], [2, 0, 0]], masses,
                 [[0, 1, 2, 1, 0]], [[1, 1, 1, 1]], [1], [.25], 3)
    actual = pbd_pulley_chain(**data)
    assert actual.position.tobytes() == actual.predicted_position.tobytes()
    for field in (actual.velocity, actual.multiplier, actual.reaction):
        assert field.tobytes() == np.zeros_like(field).tobytes()
    np.testing.assert_array_equal(actual.segment_length, 2)


def test_empty_chains(dtype):
    data = _case(dtype, [[1, 0, 0], [-0., 1, 0]], [2, 0], [], [], [], [], 3)
    data['paths'] = np.empty((0, 3), int)
    data['ratio'] = np.empty((1, 0, 2), dtype)
    data['velocity'][:] = [1, 0, 0]
    data['acceleration'][:] = [0, 2, 0]
    actual = pbd_pulley_chain(**data)
    assert actual.position.tobytes() == np.array([[[1.5, .5, 0], [-0., 1, 0]]], dtype).tobytes()
    assert actual.predicted_position.tobytes() == actual.position.tobytes()
    np.testing.assert_array_equal(actual.velocity, [[[1, 1, 0], [0, 0, 0]]])
    assert actual.multiplier.shape == (1, 0)
    assert actual.reaction.shape == (1, 0, 2, 3) and actual.segment_length.shape == (1, 0, 2)


def test_collapsed_and_return(dtype):
    data = _case(dtype, [[0, 0, 0], [3, 0, 0]], [0, 1], [[0, 1, 1, 0]], [[1, 8, 3]], [8], [0])
    actual = pbd_pulley_chain(**data)
    np.testing.assert_array_equal(actual.position, [[[0, 0, 0], [2, 0, 0]]])
    np.testing.assert_array_equal(actual.multiplier, [[-.25]])
    np.testing.assert_array_equal(actual.reaction, [[[[1, 0, 0], [0, 0, 0], [-3, 0, 0]]]])
    np.testing.assert_array_equal(actual.segment_length, [[[2, 0, 2]]])


def _dense(timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
           paths, valid, constraint_valid, iterations):
    moving = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], position.astype(float), 0.)
    predicted[moving] += timestep * (velocity[moving].astype(float) + timestep * acceleration[moving].astype(float))
    final = predicted.copy()
    tension = np.zeros(rest_length.shape)
    force = np.zeros(ratio.shape + (3,))
    lengths = np.zeros(ratio.shape)
    incidence = np.diff(np.eye(position.shape[1])[paths], axis=1)
    for env, points in enumerate(final):
        enabled = [row for row, path in enumerate(paths) if constraint_valid[env, row] and valid[env, path].all()]
        mass = np.diag(inv_mass[env].astype(float))
        for _ in range(iterations):
            for row in enabled:
                edges = incidence[row] @ points
                sizes = np.linalg.norm(edges, axis=1)
                factors = ratio[env, row].astype(float)
                pulls = edges * (factors / sizes)[:, None]
                jacobian = incidence[row].T @ pulls
                direction = mass @ jacobian
                response = np.vdot(jacobian, direction)
                excess = factors @ sizes - rest_length[env, row]
                previous = tension[env, row]
                stiffness_term = float(compliance[env, row]) / timestep**2
                tension[env, row] = max(0., (excess + response * previous) / (response + stiffness_term))
                increment = tension[env, row] - previous
                points[moving[env]] -= increment * direction[moving[env]]
                force[env, row] += increment * pulls / timestep**2
        for row in enabled:
            lengths[env, row] = np.linalg.norm(incidence[row] @ points, axis=1)
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - position[moving]) / timestep
    return predicted, final, recovered, -tension, force, lengths


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_batch(dtype, count, iterations):
    rng = np.random.default_rng(1065)
    shape = (count, 6, 3)
    data = dict(timestep=.5, position=rng.uniform(-1, 1, shape).astype(dtype),
                velocity=rng.uniform(-.5, .5, shape).astype(dtype),
                acceleration=rng.uniform(-.25, .25, shape).astype(dtype),
                inv_mass=np.tile(np.array([0, 1, .5, 2, 1, .25], dtype), (count, 1)),
                paths=np.array([[0, 1, 2, 1, 3], [4, 2, 3, 0, 5]]),
                ratio=rng.uniform(.25, 1.5, (count, 2, 4)).astype(dtype),
                rest_length=rng.uniform(2, 5, (count, 2)).astype(dtype),
                compliance=rng.uniform(.75, 2, (count, 2)).astype(dtype),
                valid=np.ones(shape[:2], bool), constraint_valid=np.ones((count, 2), bool), iterations=iterations)
    data['position'][:, 0, 2] = -0.
    data['valid'][1::5, 5] = False
    data['constraint_valid'][2::4, 0] = False
    data['ratio'][2::4, 0] = np.nan
    for field in data.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    actual = pbd_pulley_chain(**data)
    _reference_check(actual, _dense(**data), dtype)
    assert actual.position[:, 0].tobytes() == data['position'][:, 0].tobytes()
    stationary = actual.velocity[~data['valid'] | (data['inv_mass'] == 0)]
    assert stationary.tobytes() == np.zeros_like(stationary).tobytes()
    disabled = ~data['constraint_valid'] | ~data['valid'][:, data['paths']].all(axis=2)
    for field in (actual.reaction, actual.segment_length, actual.multiplier):
        assert field[disabled].tobytes() == np.zeros_like(field[disabled]).tobytes()


@pytest.mark.parametrize('field,value', [('timestep', 0.), ('iterations', -1), ('paths', np.array([[0, 2]])),
                                         ('ratio', -1.), ('rest_length', np.nan), ('compliance', -.1)])
def test_invalid(field, value):
    data = _case(np.float64, [[0, 0, 0], [1, 0, 0]], [1, 1], [[0, 1]], [[1]], [1], [0])
    if field in ('ratio', 'rest_length', 'compliance'):
        data[field].fill(value)
    else:
        data[field] = value
    with pytest.raises(ValueError):
        pbd_pulley_chain(**data)
