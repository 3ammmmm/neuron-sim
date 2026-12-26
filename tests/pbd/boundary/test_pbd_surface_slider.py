"""Analytic triangle walks and independent dense projection checks, and a comparison of both physical
execution paths to all reference fields.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_surface_slider.reference import pbd_surface_slider
from neuron_sim.pbd.boundary.pbd_surface_slider.reference import SurfaceSlider
from neuron_sim.pbd.boundary.pbd_surface_slider.reference import pbd_surface_slider as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, rows=1):
    position = np.tile(np.array([[.25, .25, .5], [.5, .25, -.25], [0, 0, 0], [1, 0, 0],
                                 [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]], dtype), (count, 1, 1))
    mass = np.zeros(position.shape[:2], dtype)
    mass[:, :rows] = 1
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=mass, points=np.arange(rows),
                triangles=np.array([[2, 3, 4], [5, 4, 3], [3, 6, 5], [7, 5, 6]]),
                adjacency=np.array([[1, -1, -1], [0, 2, -1], [3, 1, -1], [2, -1, -1]]),
                face=np.zeros((count, rows), np.int32), valid=np.ones_like(mass, bool),
                weights=np.tile(np.array([.5, .25, .25], dtype), (count, rows, 1)),
                compliance=np.zeros((count, rows), dtype), constraint_valid=np.ones((count, rows), bool), iterations=3)


def _run(data):
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_surface_slider(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    types = dict(face=np.int32, boundary=bool, no_response=bool)
    for name, field in result._asdict().items():
        assert field.dtype == types.get(name, data['position'].dtype)
        assert np.isfinite(field).all()
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    initial = np.where(data['valid'][..., None], data['position'], 0)
    for field in result.predicted_position, result.position:
        assert field[fixed].tobytes() == initial[fixed].tobytes()
    assert result.velocity[fixed].tobytes() == np.zeros_like(initial[fixed]).tobytes()
    return result


@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_free_tangent(dtype, rounds):
    data = _case(dtype)
    data['iterations'] = rounds
    data['velocity'][0, 0] = [.25, -.25, .5]
    data['acceleration'][0, 0] = [.5, 0, 1]
    data['compliance'][:] = .25
    result = _run(data)
    height = .5 if rounds else 1
    np.testing.assert_array_equal(result.predicted_position[0, 0], [.5, .125, 1])
    np.testing.assert_array_equal(result.position[0, 0], [.5, .125, height])
    np.testing.assert_array_equal(result.velocity[0, 0], [.5, -.25, 2 * height - 1])
    np.testing.assert_array_equal(result.multiplier[0, 0], [0, 0, height - 1])
    np.testing.assert_array_equal(result.weights[0, 0], [.375, .5, .125])
    assert result.face.item() == 0 and not result.no_response.item()


def test_three_edges_and_return(dtype):
    data = _case(dtype)
    data['velocity'][0, 0] = [2.75, .75, 0]
    result = _run(data)
    assert result.face.item() == 3
    np.testing.assert_array_equal(result.weights[0, 0], [.25, .375, .375])
    np.testing.assert_array_equal(result.anchor[0, 0], [1.625, .625, 0])
    data.update(position=result.position, face=result.face, weights=result.weights, velocity=-data['velocity'])
    back = _run(data)
    assert back.face.item() == 0
    np.testing.assert_array_equal(back.weights[0, 0], [.5, .25, .25])
    np.testing.assert_array_equal(back.velocity[0, 0], [-2.75, -.75, 0])


@pytest.mark.parametrize('reverse', [False, True])
def test_fold(dtype, reverse):
    data = _case(dtype)
    data['position'][0, 5] = [0, 0, 1]
    data['triangles'] = np.array([[2, 3, 4], [2, 3, 5] if reverse else [3, 2, 5]])
    data['adjacency'] = np.array([[-1, -1, 1], [-1, -1, 0]])
    data['velocity'][0, 0, 1] = -1.5
    data['compliance'][:] = .25
    data['position'][0, 0, 0] = .125
    result = _run(data)
    assert result.face.item() == 1 and not result.boundary.item()
    np.testing.assert_array_equal(result.weights[0, 0], [.375, .125, .5] if reverse else [.125, .375, .5])
    np.testing.assert_array_equal(result.anchor[0, 0], [.125, 0, .5])
    np.testing.assert_array_equal(result.position[0, 0], [.125, -.25, .5])
    np.testing.assert_array_equal(result.multiplier[0, 0], [0, .25, 0])
    np.testing.assert_array_equal(result.velocity[0, 0], [0, -1, 0])


def test_local_branch(dtype):
    data = _case(dtype, 2)
    data['adjacency'][:] = -1
    data['triangles'][1] = [5, 6, 7]
    data['position'][:, 5:] = data['position'][:, 2:5] + [0, 0, .75]
    data['face'][1] = 1
    result = _run(data)
    np.testing.assert_array_equal(result.face[:, 0], [0, 1])
    np.testing.assert_array_equal(result.position[:, 0, 2], [0, .75])


@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_crease_history(dtype, rounds):
    data = _case(dtype, 2)
    data['position'][:, 5] = [0, 0, 1]
    data['triangles'] = np.array([[2, 3, 4], [3, 2, 5]])
    data['adjacency'] = np.array([[-1, -1, 1], [-1, -1, 0]])
    data['position'][:, 0] = [.25, -.5, -.25]
    data['face'][1] = 1
    data['iterations'] = rounds
    data['compliance'][:] = .25
    result = _run(data)
    np.testing.assert_array_equal(result.face, data['face'])
    np.testing.assert_array_equal(result.anchor[:, 0], [[.25, 0, 0]] * 2)
    np.testing.assert_array_equal(result.weights[:, 0], [[.75, .25, 0], [.25, .75, 0]])
    if rounds:
        np.testing.assert_array_equal(result.position[:, 0], [[.25, -.5, -.125], [.25, -.25, -.25]])


def test_mixed_walks(dtype):
    data = _case(dtype, 129)
    branch = np.arange(129) % 4
    targets = np.array([[.25, .125], [.875, .625], [1.375, .25], [1.75, .875]], dtype)
    data['velocity'][:, 0, :2] = 2 * (targets[branch] - .25)
    expected = np.array([[.625, .25, .125], [.5, .125, .375], [.375, .375, .25], [.625, .25, .125]])
    result = _run(data)
    np.testing.assert_array_equal(result.face[:, 0], branch)
    np.testing.assert_array_equal(result.weights[:, 0], expected[branch])
    np.testing.assert_array_equal(result.velocity[:, 0, :2], data['velocity'][:, 0, :2])
    np.testing.assert_array_equal(result.position[:, 0, 2], 0)


def test_moving_edge_support(dtype):
    data = _case(dtype)
    data['position'][0, 0] = [.5, -.75, .5]
    data['inv_mass'][0, 2:4] = 2
    data['iterations'] = 1
    result = _run(data)
    np.testing.assert_array_equal(result.position[0, 0], [.5, -.375, .25])
    np.testing.assert_array_equal(result.position[0, 2:4], [[0, -.375, .25], [1, -.375, .25]])
    np.testing.assert_array_equal(result.position[0, 4], [0, 1, 0])
    np.testing.assert_array_equal(result.velocity[0, 2:4], [[0, -.75, .5]] * 2)


@pytest.mark.parametrize('lock', [False, True])
@pytest.mark.parametrize('horizontal', [.625, 1.25])
def test_boundary_and_release(dtype, lock, horizontal):
    data = _case(dtype)
    data['adjacency'][:] = -1
    data['velocity'][0, 0] = [2 * horizontal - .5, -2, 0]
    data.update(lock_edge=lock, iterations=1)
    result = _run(data)
    end = min(horizontal, 1)
    np.testing.assert_array_equal(result.anchor[0, 0], [end, 0, 0])
    np.testing.assert_array_equal(result.weights[0, 0], [1 - end, end, 0])
    np.testing.assert_array_equal(result.position[0, 0], [end, 0, 0] if lock else [horizontal, -.75, 0])
    np.testing.assert_array_equal(result.multiplier[0, 0], [0, 0, -.5])
    assert result.boundary.item() == (not lock)
    data.update(position=result.position, face=result.face, weights=result.weights)
    data['velocity'][0, 0] = 2 * (np.array([.25, .5, 0]) - result.position[0, 0])
    released = _run(data)
    np.testing.assert_array_equal(released.position[0, 0], [.25, .5, 0])
    assert not released.boundary.item()


def test_first_exit_from_history(dtype):
    data = _case(dtype, 2)
    data['position'][:, 0] = [1.75, -.25, 0]
    data['weights'][:, 0] = [[.75, .125, .125], [.125, .625, .25]]
    data.update(lock_edge=False, iterations=0)
    result = _run(data)
    np.testing.assert_array_equal(result.face[:, 0], [0, 2])
    np.testing.assert_array_equal(result.anchor[:, 0], [[1, 0, 0], [1.75, 0, 0]])


def _dense(data):
    dt = float(data['timestep'])
    original = data['position'].astype(float)
    speed = data['velocity'].astype(float) + dt * data['acceleration'].astype(float)
    predicted = original + dt * np.where(data['inv_mass'][..., None] > 0, speed, 0)
    state = predicted.copy()
    weights, anchor, multiplier = (np.zeros(data['weights'].shape) for _ in range(3))
    for env, particles in enumerate(state):
        inverse = np.diag(data['inv_mass'][env].repeat(3).astype(float))
        for sweep in range(data['iterations'] + 1):
            for row, point in enumerate(data['points']):
                nodes = data['triangles'][data['face'][env, row]]
                vertices = particles[nodes]
                basis = (vertices[1:] - vertices[0]).T
                coordinates = np.linalg.solve(basis.T @ basis, basis.T @ (particles[point] - vertices[0]))
                bary = np.r_[1 - coordinates.sum(), coordinates]
                assert min(bary) > 0
                weights[env, row] = bary
                anchor[env, row] = vertices[0] + basis @ coordinates
                if sweep == data['iterations']:
                    continue
                normal = np.linalg.qr(basis, mode='complete')[0][:, 2]
                coefficients = np.zeros(len(particles))
                coefficients[point], coefficients[nodes] = 1, -bary
                jacobian = np.kron(coefficients, normal)
                alpha = float(data['compliance'][env, row]) / dt**2
                error = jacobian @ particles.ravel() + alpha * normal @ multiplier[env, row]
                increment = -error / (jacobian @ inverse @ jacobian + alpha)
                particles += (inverse @ jacobian * increment).reshape(-1, 3)
                multiplier[env, row] += normal * increment
    return predicted, state, (state - original) / dt, weights, anchor, multiplier


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 2), (129, 4)])
@pytest.mark.parametrize('support', [False, True])
def test_shared_nodes(dtype, count, rounds, support):
    data = _case(dtype, count, 2)
    rng = np.random.default_rng(58)
    data['position'][:, 1] = [.625, .6875, -.125]
    data['position'][:, 5, 2] = .1875
    data['face'][:, 1] = 1
    data['inv_mass'][:, :6] = [.75, 0 if support else 1.25, .5, 1.5, .25, 1]
    for name in 'velocity', 'acceleration':
        data[name][:] = rng.uniform(-.04, .04, data[name].shape)
    data['compliance'][:] = rng.uniform(.125, .375, (count, 2))
    data['iterations'] = rounds
    result = _run(data)
    np.testing.assert_array_equal(result.face, data['face'])
    assert not result.no_response.any() and not result.boundary.any()
    fields = (result.predicted_position, result.position, result.velocity,
              result.weights, result.anchor, result.multiplier)
    for actual, expected in zip(fields, _dense(data), strict=True):
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        assert ratio.max() <= 1


def test_inactive_and_degenerate(dtype):
    data = _case(dtype, 6)
    data['inv_mass'][0] = 0
    data['position'][1, 4] = [.5, 0, 0]
    data['constraint_valid'][2] = False
    data['face'][2] = -1
    data['weights'][2] = np.nan
    data['valid'][3, 3] = False
    data['valid'][4, 0] = False
    data['position'][5, 5] = [.5, .5, 0]
    data['position'][5, 0] = [.75, .75, .5]
    result = _run(data)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.face[:, 0], [0, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(result.weights[1:], 0)
    np.testing.assert_array_equal(result.anchor[1:], 0)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.position, result.predicted_position)


@pytest.mark.parametrize('neighbor', [-2, 4, 0, -1, 3])
def test_invalid_adjacency(dtype, neighbor):
    data = _case(dtype)
    data['adjacency'][0, 0] = neighbor
    if neighbor == 3:
        data['adjacency'][3, 0] = 0
    with pytest.raises(ValueError, match='neighbor'):
        _run(data)


@pytest.mark.parametrize('key,value', [('face', -1), ('face', 4), ('weights', .5), ('compliance', -.125)])
def test_invalid_history(dtype, key, value):
    data = _case(dtype)
    data[key][:] = value
    with pytest.raises(ValueError):
        _run(data)


def test_empty(dtype):
    data = _case(dtype, 7, 0)
    result = _run(data)
    assert result.face.shape == (7, 0) and result.weights.shape == (7, 0, 3)
    np.testing.assert_array_equal(result.position, data['position'])


def _check(data, actual, expected):
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    ratios = {}
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == ref.shape and result.dtype == ref.dtype, name
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(result, ref, strict=True, err_msg=name)
            continue
        ratio = abs(result.astype(float) - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float))))
        ratios[name] = float(ratio.max(initial=0))
        assert ratios[name] <= 1, (name, ratios, np.unravel_index(ratio.argmax(), ratio.shape))
        if name in ('predicted_position', 'position', 'velocity'):
            assert result[fixed].tobytes() == ref[fixed].tobytes()
        else:
            assert result[expected.no_response].tobytes() == ref[expected.no_response].tobytes()
    silent = expected.no_response.all(axis=1)
    for result, ref in zip(actual[:3], expected[:3], strict=True):
        assert result[silent].tobytes() == ref[silent].tobytes()


@pytest.fixture(params=(pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)))
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.boundary.pbd_surface_slider import kernel as slider

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None):
        expected = reference(**data)
        model, packed = slider.prepare(**data)
        if kernel is None:
            kernel = slider.build(model)
        assert kernel.sbuf_peak <= 212984
        assert kernel.writes == expected._fields
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'trn2':
                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                result = kernel.simulate_batch(*args)
            assert len(result) == 9
            assert all(array.shape[:2] == (128, 1) for array in result)
            batches.append(result)
        assert len(batches) == (packed.nenv + 127) // 128
        arrays = []
        for pieces, ref in zip(zip(*batches, strict=True), expected, strict=True):
            field = np.concatenate(pieces)[:packed.nenv, 0]
            if ref.ndim == 2:
                assert field.shape[-1] == 1
                field = field[..., 0]
            if ref.dtype == bool:
                assert field.dtype == np.int32 and np.isin(field, (0, 1)).all()
                field = field.astype(bool)
            arrays.append(field)
        actual = SurfaceSlider(*arrays)
        _check(data, actual, expected)
        return actual, kernel

    return execute


def _pair(envs, rows=1):
    data = _case(np.float32, envs, rows)
    data.update(triangles=data['triangles'][:2], adjacency=np.array([[1, -1, -1], [0, -1, -1]]), iterations=1)
    return data


def test_history_and_tail(run):
    data = _case(np.float32, 129)
    data.update(iterations=0)
    targets = np.array([[.25, .125], [.875, .625], [1.375, .25], [1.75, .875]], np.float32)
    branch = (np.arange(129) + 1) % 4
    data['velocity'][:, 0, :2] = 2 * (targets[branch] - .25)
    data['velocity'][[0, 128], 0, :2] = [3., -1.]
    data['weights'][[0, 128], 0] = [[.75, .125, .125], [.125, .625, .25]]
    actual, _ = run(data)
    branch[[0, 128]] = [0, 2]
    np.testing.assert_array_equal(actual.face[:, 0], branch)


def test_reuse_frame(run):
    data = _pair(7)
    data['velocity'][::2, 0, :2] = 1
    first, kernel = run(data)
    data.update(position=first.position, face=first.face, weights=first.weights)
    data['velocity'][:, 0, :2] = 0
    data['velocity'][0, 0, :2] = -1
    data['velocity'][1, 0, :2] = 1
    data['position'][:, 5, 2] = .25
    second, _ = run(data, kernel)
    np.testing.assert_array_equal(second.face[:, 0], [0, 1, 1, 0, 1, 0, 1])


def test_fold_and_revisit(run):
    data = _pair(7)
    data.update(triangles=np.array([[2, 3, 4], [3, 2, 5]]), adjacency=np.array([[-1, -1, 1], [-1, -1, 0]]),
                iterations=2)
    data['position'][:, 5] = [0, 0, 1]
    data['position'][:, 0] = [.25, -.5, -.25]
    data['face'][1::2] = 1
    data['position'][0, 0, 2] = .5
    data['compliance'][:] = .25
    actual, _ = run(data)
    np.testing.assert_array_equal(actual.face[:, 0], [1, 1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(actual.multiplier[0, 0], [0, .25, 0])


@pytest.mark.parametrize('lock', [False, True])
def test_open_edge(run, lock):
    data = _pair(1)
    data.update(lock_edge=lock)
    data['position'][0, 0] = [.5, -.75, .5]
    data['inv_mass'][0, 2:4] = 2
    actual, _ = run(data)
    assert actual.boundary.item() == (not lock)
    np.testing.assert_array_equal(actual.position[0, 0], [.5, -.375 if lock else -.75, .25])


def test_disabled_degenerate_fixed(run):
    data = _pair(7)
    data['inv_mass'][0] = 0
    data['position'][1, 4] = [.5, 0, 0]
    data['constraint_valid'][2] = False
    data['face'][2] = -1
    data['weights'][2] = np.nan
    data['compliance'][2] = np.nan
    data['valid'][3, 3] = False
    data['valid'][4, 0] = False
    data['inv_mass'][~data['valid']] = np.nan
    data['position'][~data['valid']] = np.nan
    data['position'][5, 5] = [.5, .5, 0]
    data['position'][5, 0] = [.75, .75, .5]
    data['position'][:, 2, 0] = -0.
    actual, _ = run(data)
    np.testing.assert_array_equal(actual.face[:, 0], [0, -1, -1, -1, -1, -1, 0])


def test_shared_dynamic(run):
    data = _pair(7, 2)
    data.update(iterations=3)
    rng = np.random.default_rng(158)
    data['position'][:, 1] = [.625, .6875, -.125]
    data['position'][:, 5, 2] = .1875
    data['face'][1::2, 1] = 1
    data['inv_mass'][:, :6] = [.75, 1.25, .5, 1.5, .25, 1]
    data['inv_mass'][::3, 1] = 0
    for name in ('velocity', 'acceleration'):
        data[name][:] = rng.uniform(-.04, .04, data[name].shape)
    data['compliance'][:] = rng.uniform(.125, .375, (7, 2))
    actual, _ = run(data)
    assert (actual.face[:, 1] == 1).all()
    assert np.any(actual.position[:, 3:5] != actual.predicted_position[:, 3:5])
