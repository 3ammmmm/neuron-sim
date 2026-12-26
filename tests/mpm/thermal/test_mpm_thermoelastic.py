"""Independent matrix solves, spatial StVK form and scalar node accumulation.

Compare runtime particle inputs and all eleven thermoelastic outputs at both levels.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_thermoelastic.reference import mpm_thermoelastic


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_inputs(dtype, nenv=1, count=1):
    shape = (nenv, count)
    directions = [[1, -1, 0.5], [0, 1, 1], [-1, 0, -1.5]]
    return dict(
        deformation_gradient=np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy(),
        temperature=np.full(shape, 24, dtype=dtype), reference_temperature=20, expansion_coefficient=0.25,
        reference_volume=0.5, lame_lambda=2, shear_modulus=1,
        node_index=np.broadcast_to(np.array([3, 0, 2], np.int32), (*shape, 3)).copy(),
        weight_gradient=np.broadcast_to(np.array(directions, dtype=dtype), (*shape, 3, 3)).copy(),
        particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 3), bool), nnode=5)


def _det(matrix):
    first, second, third = matrix
    return (first[0] * (second[1] * third[2] - second[2] * third[1])
            - first[1] * (second[0] * third[2] - second[2] * third[0])
            + first[2] * (second[0] * third[1] - second[1] * third[0]))


def _reference_check(data, valid=None, exact=True):
    actual = mpm_thermoelastic(**data)
    if valid is None:
        valid = data['particle_valid']
    np.testing.assert_array_equal(actual.valid, valid, strict=True)
    shape = valid.shape
    dtype = data['deformation_gradient'].dtype
    expected = {name: np.zeros((*shape, 3, 3)) for name in ('thermal_gradient', 'elastic_gradient', 'piola', 'tau')}
    for name in ('thermal_ratio', 'elastic_ratio', 'volume_ratio', 'volume'):
        expected[name] = np.zeros(shape)
    expected['slot_force'] = np.zeros(data['weight_gradient'].shape)
    expected['grid_force'] = np.zeros((shape[0], data['nnode'], 3))
    magnitude = np.zeros_like(expected['grid_force'])

    def field(name, index):
        return float(np.broadcast_to(np.asarray(data[name], dtype=dtype), shape)[index])

    for index in np.ndindex(shape):
        if not valid[index]:
            continue
        total = data['deformation_gradient'][index].astype(float)
        delta = field('temperature', index) - field('reference_temperature', index)
        thermal = np.diag([1 + delta * field('expansion_coefficient', index)] * 3)
        elastic = np.linalg.solve(thermal.T, total.T).T
        left = elastic @ elastic.T
        response = (field('shear_modulus', index) * (left - np.eye(3))
                    + field('lame_lambda', index) * (left.trace() - 3) / 2 * np.eye(3))
        tau = response @ left
        initial = field('reference_volume', index)
        expected['thermal_gradient'][index] = thermal
        expected['elastic_gradient'][index] = elastic
        expected['thermal_ratio'][index] = _det(thermal)
        expected['elastic_ratio'][index] = _det(elastic)
        expected['volume_ratio'][index] = _det(total)
        expected['volume'][index] = initial * _det(total)
        expected['piola'][index] = response @ elastic @ np.linalg.inv(thermal).T
        expected['tau'][index] = tau
        for slot, node in enumerate(data['node_index'][index]):
            if not data['neighbor_valid'][index][slot]:
                continue
            direction = data['weight_gradient'][index][slot].astype(float)
            if not direction.any():
                continue
            force = -initial * tau.dot(direction)
            expected['slot_force'][index][slot] = force
            expected['grid_force'][index[0], node] += force
            magnitude[index[0], node] += abs(force)

    peak = 0.0
    for name, reference in expected.items():
        result = getattr(actual, name)
        assert result.shape == reference.shape and result.dtype == dtype
        if exact:
            np.testing.assert_array_equal(result, reference, err_msg=name)
        else:
            scale = magnitude if name == 'grid_force' else abs(reference)
            error = abs(result - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
            assert error.max() <= 1, name
            peak = max(peak, error.max())
    return actual


@pytest.mark.parametrize('stretch', [0.5, 1, 1.25])
@pytest.mark.parametrize('rotate', [False, True])
def test_free_expansion(dtype, stretch, rotate):
    data = _reference_inputs(dtype)
    data['temperature'][:] = 20 + 4 * (stretch - 1)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) if rotate else np.eye(3)
    data['deformation_gradient'][:] = stretch * rotation
    result = _reference_check(data)
    assert not result.tau.any() and not result.slot_force.any()


@pytest.mark.parametrize('temperature', [18, 24], ids=['cooling', 'heating'])
def test_constrained(dtype, temperature):
    data = _reference_inputs(dtype)
    data['temperature'][:] = temperature
    result = _reference_check(data)
    assert np.sign(result.tau[0, 0, 0, 0]) == np.sign(20 - temperature)
    np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_materials(dtype, nenv):
    data = _reference_inputs(dtype, nenv, 4)
    data.update(reference_temperature=np.array([20, 26, 20, 28]), expansion_coefficient=[0.25, 0.25, 0, -0.25],
                lame_lambda=[2, 1, 3, 0], shear_modulus=[1, 2, 0.5, 4], reference_volume=[0.5, 1, 2, 0.25])
    data['deformation_gradient'][:] = [[1, 0.5, 0], [0, 0.75, -0.25], [0, 0, 1.25]]
    data['deformation_gradient'][:, 2, 2, 0] = np.arange(nenv) % 5 * 0.25
    data['node_index'][:, 1, 2] = 3
    data['node_index'][:, 0, 1] = np.arange(nenv) % 5
    data['neighbor_valid'][::2, 3, 0] = False
    data['particle_valid'][1::3, 1] = False
    _reference_check(data)


def test_invalid_particles(dtype):
    data = _reference_inputs(dtype, 129, 10)
    data['particle_valid'][:, 0] = False
    data['deformation_gradient'][0, 1:5, 0, 0] = [0, -1, np.nan, np.inf]
    data['temperature'][0, 5:8] = [16, 15, np.nan]
    data['reference_volume'] = np.ones((129, 10), dtype=dtype)
    data['reference_volume'][0, 8] = 0
    if dtype == np.float32:
        margin = 16 * np.finfo(dtype).eps
        stretch = 1 + (data['temperature'] - 20) * 0.25
        near = ((abs(data['deformation_gradient'][..., 0, 0]) < margin) | (abs(stretch) < margin)
                | (abs(data['reference_volume']) < margin))
        assert near.mean() <= 0.01
    valid = data['particle_valid'].copy()
    valid[0, :9] = False
    data['node_index'][~valid] = -5
    data['weight_gradient'][~valid] = np.nan
    with np.errstate(all='raise'):
        _reference_check(data, valid)


def test_no_support(dtype):
    data = _reference_inputs(dtype)
    data['node_index'][:] = -1
    data['neighbor_valid'][..., :2] = False
    data['weight_gradient'][..., :2, :] = np.nan
    data['weight_gradient'][..., 2, :] = 0
    result = _reference_check(data)
    assert result.tau.any() and not result.grid_force.any()


@pytest.mark.parametrize('node', [-1, 5])
def test_active_bad_index(dtype, node):
    data = _reference_inputs(dtype)
    data['node_index'][0, 0, 0] = node
    with pytest.raises(IndexError, match='active node'):
        mpm_thermoelastic(**data)


def test_float32_nonbinary():
    data = _reference_inputs(np.float32, 129, 3)
    rng = np.random.default_rng(22)
    data['temperature'][:] = rng.uniform(5, 40, (129, 3))
    data['expansion_coefficient'] = np.array([0.003, 0.007, -0.005], np.float32)
    data['deformation_gradient'] += rng.uniform(-0.1, 0.1, (129, 3, 3, 3)).astype(np.float32)
    data['weight_gradient'][:] = rng.uniform(-1, 1, (129, 3, 3, 3))
    _reference_check(data, exact=False)


def _kernel_inputs(case, nenv):
    shape = (nenv, 3)
    env = np.arange(nenv)[:, None]
    total = np.broadcast_to(np.eye(3, dtype=np.float32), (*shape, 3, 3)).copy()
    temperature = np.full(shape, 22, np.float32)
    alpha = np.full(shape, .125, np.float32)
    initial = np.full(shape, .5, np.float32)
    lame = np.ones(shape, np.float32)
    shear = np.full(shape, .5, np.float32)
    index = np.broadcast_to(np.array([[0, 1, 0], [1, 2, 0], [2, 2, 1]], np.int32), (*shape, 3)).copy()
    index[:, :, 1] = (index[:, :, 1] + env) % 4
    gradient = np.broadcast_to(np.array([[1, -.5, .25], [-.25, 1, .5], [-.75, -.5, -.75]], np.float32),
                               (*shape, 3, 3)).copy()
    particles = np.ones(shape, bool)
    neighbors = np.ones(index.shape, bool)
    if case in ('free', 'rotated'):
        temperature[:] = [16, 20, 28]
        total *= np.array([.5, 1, 2], np.float32)[None, :, None, None]
        if case == 'rotated':
            total[:] = total @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    elif case == 'cooling':
        temperature[:] = 18
    elif case == 'materials':
        alpha[:] = [.125, 0, -.0625]
        lame[:] = [.5, .25, 1.5]
        shear[:] = [1, .75, .25]
        initial[:] = [.25, .75, .125]
        total[:, :, 1, 0] = .25
        total[:, :, 2, 2] = 1.125
        shear[1::2] = shear[1::2, ::-1]
    elif case == 'shared':
        index[:] = 2
        gradient[:, :, 2] *= .5
        total[:, :, 0, 0] = 1.5
        total[:, :, 0, 2] = env % 5 * .125
    elif case == 'empty':
        index[:] = -1
        neighbors[..., :2] = False
        gradient[..., :2, :] = np.nan
        gradient[..., 2, :] = 0
    elif case == 'masked':
        particles[:, 0] = False
        total[:, 1, 1, 1] = -1
        neighbors[:, 2, 0] = False
        gradient[:, :2] = np.nan
        gradient[:, 2, 0] = np.nan
        index[:, :2] = -1
    elif case == 'invalid':
        temperature[:3, 0] = [12, 10, np.nan]
        total[:3, 1, 0, 0] = [0, np.nan, np.inf]
        initial[:3, 2] = [0, -1, np.inf]
        lame[3, 0], shear[3, 1] = np.nan, np.inf
        assert 3 / particles.size <= .01
    elif case == 'random':
        rng = np.random.default_rng(122)
        total += rng.uniform(-.12, .12, total.shape).astype(np.float32)
        temperature[:] = rng.uniform(10, 40, shape)
        alpha[:] = [.003, -.004, .007]
        gradient[:] = rng.uniform(-1, 1, gradient.shape)
        index[:] = rng.integers(0, 4, index.shape)
    return dict(deformation_gradient=total, temperature=temperature,
                reference_temperature=np.full(shape, 20, np.float32),
                expansion_coefficient=alpha, reference_volume=initial, lame_lambda=lame, shear_modulus=shear,
                node_index=index, weight_gradient=gradient, particle_valid=particles, neighbor_valid=neighbors, nnode=4)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.mpm.thermal.mpm_thermoelastic import kernel
    from neuron_sim.runtime.conv import CAPACITY

    result = kernel.build(nparticle=3, nneighbor=3, nnode=4)
    assert 0 < result.sbuf_peak <= CAPACITY
    assert result.instructions['DMA'] == 22
    return result


def _compiled(program, data, expected, tmp_path, monkeypatch):
    from tests.support.compiled import compile_trn2

    nenv = len(data['temperature'])
    batches = []
    for batch, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **data))):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32
        assert np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    results = []
    for parts, ref in zip(zip(*batches, strict=True), expected, strict=True):
        physical = np.concatenate(parts).reshape(-1, *ref.shape[1:])
        padding = physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
        results.append(physical[:nenv])
    return results


def _kernel_check(data, actual, expected):
    magnitude = np.zeros_like(expected.grid_force, dtype=np.float64)
    env, particle, slot = np.nonzero(np.any(expected.slot_force != 0, axis=-1))
    np.add.at(magnitude, (env, data['node_index'][env, particle, slot]), abs(expected.slot_force[env, particle, slot]))
    np.testing.assert_array_equal(actual[-1], expected.valid)
    inactive = ~data['neighbor_valid'] | ~np.any(data['weight_gradient'] != 0, axis=-1)
    assert not np.any(actual[8][inactive])
    assert not np.any(actual[9][magnitude == 0])
    for name, result, ref in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert result.dtype == np.float32 and result.shape == ref.shape
        scale = magnitude if name == 'grid_force' else abs(ref.astype(float))
        error = abs(result.astype(float) - ref)
        relative = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(relative.argmax(), relative.shape)
        assert relative.max() <= 1, (name, worst, result[worst], ref[worst])
        if name != 'grid_force':
            assert not np.any(result[~expected.valid])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [(case, size) for case in (
    'free', 'rotated', 'heating', 'cooling', 'materials', 'shared', 'masked', 'empty') for size in (1, 7)]
    + [('random', 129), ('invalid', 129)])
def test_response(level, case, nenv, program, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_thermoelastic import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _kernel_inputs(case, nenv)
    expected = mpm_thermoelastic(**data)
    if level == 'nki':
        with simulator_only():
            actual = kernel.run(**data)
        assert actual.valid.dtype == bool
    else:
        actual = _compiled(program, data, expected, tmp_path, monkeypatch)
    _kernel_check(data, actual, expected)
    if case in ('free', 'rotated'):
        assert not np.any(actual[7]) and not np.any(actual[9])
    if case in ('heating', 'cooling'):
        assert np.all(actual[7][..., 0, 0] < 0) if case == 'heating' else np.all(actual[7][..., 0, 0] > 0)


@pytest.mark.simulator
def test_nki_broadcast_and_bad_index():
    from neuron_sim.mpm.thermal.mpm_thermoelastic import kernel

    data = _kernel_inputs('materials', 7)
    data.update(reference_temperature=20., reference_volume=.5, lame_lambda=np.array([1., .75, .5], np.float32))
    _kernel_check(data, kernel.run(**data), mpm_thermoelastic(**data))
    data['node_index'][1, 0, 2] = 4
    with pytest.raises(IndexError, match='active node'):
        kernel.run(**data)
