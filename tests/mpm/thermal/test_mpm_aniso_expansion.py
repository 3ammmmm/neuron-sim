"""Dense thermal solves, spatial StVK response and independent nodal assembly.

Fieldwise checks of the resident MPM split and shared-node reduction.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_aniso_expansion.reference import mpm_aniso_expansion


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_inputs(dtype, nenv=1, count=1):
    shape = (nenv, count)

    def particles(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (*shape, *np.shape(value))).copy()

    return dict(deformation_gradient=particles(np.eye(3)), temperature=np.full(shape, 24, dtype=dtype),
                reference_temperature=20, expansion_coefficient=particles([1/16, 1/32, 1/64]),
                reference_axes=particles(np.eye(3)), reference_volume=0.25, lame_lambda=0.5, shear_modulus=0.75,
                node_index=np.broadcast_to([2, 0, 2, 1], (*shape, 4)).copy(),
                weight_gradient=particles([[1, 0, -1], [0, 1, 0], [-1, 1, 0], [0, -2, 1]]),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 4), bool), nnode=4)


def _check(data, valid=None, bad_axes=None, nonpositive=None):
    result = mpm_aniso_expansion(**data)
    dtype = data['deformation_gradient'].dtype
    if valid is None:
        valid = data['particle_valid']
    shape = valid.shape
    for actual, expected in ((result.valid, valid), (result.invalid_frame, bad_axes),
                             (result.nonpositive_stretch, nonpositive)):
        np.testing.assert_array_equal(actual, np.zeros(shape, bool) if expected is None else expected, strict=True)

    reference = {name: np.zeros((*shape, 3, 3)) for name in ('thermal_gradient', 'elastic_gradient', 'piola', 'tau')}
    reference['slot_force'] = np.zeros(data['weight_gradient'].shape)
    reference['grid_force'] = np.zeros((shape[0], data['nnode'], 3))
    magnitude = np.zeros_like(reference['grid_force'])

    def field(name, *tail):
        return np.broadcast_to(np.asarray(data[name], dtype=dtype), (*shape, *tail)).astype(float)

    delta = field('temperature') - field('reference_temperature')
    axes = field('reference_axes', 3, 3)
    coefficients = field('expansion_coefficient', 3)
    initial = field('reference_volume')
    lame = field('lame_lambda')
    shear = field('shear_modulus')
    for env, particle in zip(*np.nonzero(valid), strict=True):
        index = env, particle
        total = data['deformation_gradient'][index].astype(float)
        thermal = np.eye(3)
        for axis, coefficient in zip(axes[index], coefficients[index], strict=True):
            thermal += delta[index] * coefficient * np.outer(axis, axis)
        elastic = np.linalg.solve(thermal.T, total.T).T
        left = elastic @ elastic.T
        spatial = shear[index] * (left - np.eye(3)) + lame[index] * (left.trace() - 3) / 2 * np.eye(3)
        tau = spatial @ left
        reference['thermal_gradient'][index] = thermal
        reference['elastic_gradient'][index] = elastic
        reference['tau'][index] = tau
        reference['piola'][index] = np.linalg.solve(total, tau.T).T
        for slot, node in enumerate(data['node_index'][index]):
            if not data['neighbor_valid'][index][slot]:
                continue
            direction = data['weight_gradient'][index][slot].astype(float)
            if not direction.any():
                continue
            force = -initial[index] * tau.dot(direction)
            reference['slot_force'][index][slot] = force
            reference['grid_force'][env, node] += force
            magnitude[env, node] += abs(force)

    peak = 0.
    for name, expected in reference.items():
        actual = getattr(result, name)
        assert actual.dtype == dtype and actual.shape == expected.shape
        scale = magnitude if name == 'grid_force' else abs(expected)
        error = abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert error.max() <= 1, (name, error.max())
        peak = max(peak, error.max())
        if name != 'grid_force':
            np.testing.assert_array_equal(actual[~valid], 0)
    np.testing.assert_array_equal(result.grid_force[magnitude == 0], 0)
    return result


@pytest.mark.parametrize('temperature', [16, 20, 24])
def test_reference_free(dtype, temperature):
    data = _reference_inputs(dtype)
    data['temperature'].fill(temperature)
    data['reference_axes'] = np.eye(3, dtype=dtype)[[2, 0, 1]]
    data['deformation_gradient'][0, 0] = np.diag(1 + (temperature - 20) * np.array([1/32, 1/64, 1/16]))
    result = _check(data)
    np.testing.assert_array_equal(result.elastic_gradient[0, 0], np.eye(3))
    for field in (result.piola, result.tau, result.slot_force, result.grid_force):
        np.testing.assert_array_equal(field, 0)


def test_oblique_free(dtype):
    data = _reference_inputs(dtype)
    data['reference_axes'] = np.array([[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]], dtype=dtype)
    data['expansion_coefficient'] = [0.125, 0, 0]
    axis = data['reference_axes'][0]
    data['deformation_gradient'][0, 0] += 0.5 * np.outer(axis, axis)
    result = _check(data)
    np.testing.assert_array_equal(result.elastic_gradient[0, 0], np.eye(3))
    for field in (result.piola, result.tau, result.slot_force, result.grid_force):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('temperature', [16, 24])
def test_constrained(dtype, temperature):
    data = _reference_inputs(dtype)
    data['temperature'].fill(temperature)
    result = _check(data)
    assert np.all(np.diag(result.tau[0, 0]) * (temperature - 20) < 0)


@pytest.mark.parametrize('isotropic', [False, True])
def test_reference_rotated_shear(dtype, isotropic):
    data = _reference_inputs(dtype)
    data['reference_axes'] = [[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]]
    data['deformation_gradient'][0, 0] = [[1, 0.25, 0], [0, 1, -0.125], [0.125, 0, 1.125]]
    if isotropic:
        data['expansion_coefficient'] = [1/16] * 3
    result = _check(data)
    if isotropic:
        np.testing.assert_array_equal(result.thermal_gradient[0, 0], 1.25 * np.eye(3))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_shared_grid(dtype, nenv):
    data = _reference_inputs(dtype, nenv, 3)
    data['reference_axes'][:, 1] = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    data['reference_axes'][:, 2] = np.eye(3)[::-1]
    data['expansion_coefficient'] = [[0.04, -0.02, 0.01], [0, 0.03, 0.02], [0.02, 0.01, -0.03]]
    data['temperature'][:] = np.linspace(17, 23, nenv)[:, None] + [1, -1, 2]
    data['reference_temperature'] = [20, 19, 21]
    data['reference_volume'] = [0.3, 0.25, 0.125]
    data['lame_lambda'] = [0.5, 0.25, 0.4]
    data['shear_modulus'] = [0.25, 0.5, 0.3]
    data['deformation_gradient'][:, 1, 2, 0] = np.linspace(-0.25, 0.25, nenv)
    data['deformation_gradient'][:, 2, 1, 1] = 1.125
    data['neighbor_valid'][::2, 1, 0] = False
    data['node_index'][::2, 1, 0] = -1
    _check(data)


def test_invalid_isolation(dtype):
    data = _reference_inputs(dtype, 129, 2)
    data['reference_axes'][0, 0, 0] = [1, 1, 0]
    data['reference_axes'][1, 0, 2] = [0, 1, 0]
    data['reference_axes'][2, 0, 1] = np.nan
    data['expansion_coefficient'][3, 0, 2] = -0.25
    data['expansion_coefficient'][4, 0, :2] = -0.5
    data['expansion_coefficient'][5, 0, 0] = np.inf
    data['deformation_gradient'][6, 0, 0, 0] = -1
    data['particle_valid'][7, 0] = False
    data['reference_axes'][7, 0] = 0
    data['expansion_coefficient'][7, 0] = -1
    data['node_index'][:8, 0] = -1
    valid = data['particle_valid'].copy()
    valid[:8, 0] = False
    bad_axes = np.zeros_like(valid)
    bad_axes[:3, 0] = True
    nonpositive = np.zeros_like(valid)
    nonpositive[3:5, 0] = True
    _check(data, valid, bad_axes, nonpositive)


def test_reference_empty_support(dtype):
    data = _reference_inputs(dtype)
    data['node_index'].fill(99)
    data['neighbor_valid'][..., :3] = False
    data['weight_gradient'][..., 3, :] = 0
    result = _check(data)
    assert result.tau.any()
    np.testing.assert_array_equal(result.slot_force, 0)
    np.testing.assert_array_equal(result.grid_force, 0)
    data['neighbor_valid'][..., 0] = True
    with pytest.raises(IndexError):
        mpm_aniso_expansion(**data)


BOUND = 16 * float(np.finfo(np.float32).eps)


def _kernel_inputs(nenv):
    shape = (nenv, 2)

    def field(value):
        return np.broadcast_to(np.asarray(value, np.float32), (*shape, *np.shape(value))).copy()

    return dict(deformation_gradient=field(np.eye(3)), temperature=field(24), reference_temperature=20,
                expansion_coefficient=field([.03125, -.015625, .0078125]), reference_axes=field(np.eye(3)),
                reference_volume=field(.25), lame_lambda=field(.75), shear_modulus=field(.625),
                node_index=np.broadcast_to([2, 0, 2, 1], (*shape, 4)).astype(np.int32),
                weight_gradient=field([[1, 0, -.5], [0, 1, 0], [-1, 1, 0], [0, -2, .5]]),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 4), bool), nnode=4)


def _compare(actual, expected, inputs):
    assert actual._fields == expected._fields
    for name, value, reference in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype == bool:
            np.testing.assert_array_equal(value, reference, err_msg=name)
            continue
        assert np.isfinite(value).all(), name
        scale = np.abs(reference.astype(float))
        if name == 'grid_force':
            scale.fill(0)
            env, particle, slot = np.nonzero(np.any(expected.slot_force != 0, axis=-1))
            nodes = inputs['node_index'][env, particle, slot]
            np.add.at(scale, (env, nodes), np.abs(expected.slot_force[env, particle, slot].astype(float)))
        else:
            np.testing.assert_array_equal(value[~expected.valid], 0, err_msg=name)
        error = np.abs(value.astype(float) - reference)
        ratio = error / (BOUND * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], reference[worst])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_aniso_expansion import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    kernel = device.build(nparticle=2, nslot=4, nnode=4)
    if request.param == 'trn2':
        from tests.support.compiled import compile_trn2

    def launch(inputs, frame=0):
        data = device.pack(**inputs)
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            if request.param == 'nki':
                with simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            for mask in outputs[-3:]:
                assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        values = []
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            host = getattr(data, name)
            result = np.concatenate(parts)[:data.nenv].reshape(host.shape)
            values.append(result.astype(bool) if host.dtype == bool else result)
        actual = device.AnisoExpansionResult(*values)
        _compare(actual, mpm_aniso_expansion(**inputs), inputs)
        return actual

    return launch


@pytest.mark.simulator
@pytest.mark.parametrize('temperature', [16, 24])
def test_kernel_free(check, temperature):
    inputs = _kernel_inputs(1)
    inputs['temperature'] = temperature
    stretch = 1 + (temperature - 20) * inputs['expansion_coefficient']
    inputs['deformation_gradient'] *= stretch[..., None, :]
    result = check(inputs)
    assert result.valid.all()
    for field in result[2:6]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
def test_directional_constraint(check):
    inputs = _kernel_inputs(7)
    inputs['expansion_coefficient'][..., 1:] = 0
    inputs['lame_lambda'] = 0
    result = check(inputs)
    assert (result.tau[..., 0, 0] < 0).all()
    np.testing.assert_array_equal(result.tau[..., 1:, :], 0)


@pytest.mark.simulator
def test_kernel_rotated_shear(check):
    inputs = _kernel_inputs(7)
    inputs['reference_axes'] = [[.6, .8, 0], [-.8, .6, 0], [0, 0, -1]]
    inputs['deformation_gradient'][..., 0, 2] = .24
    inputs['deformation_gradient'][..., 1, 0] = -.17
    result = check(inputs)
    assert (result.thermal_gradient[..., 0, 1] > 0).all()
    assert not np.array_equal(result.piola, result.tau)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_kernel_shared_grid(check, nenv):
    inputs = _kernel_inputs(nenv)
    rng = np.random.default_rng(163)
    inputs['temperature'][:] = rng.uniform(14, 26, (nenv, 2))
    inputs['deformation_gradient'] += rng.uniform(-.1, .1, (nenv, 2, 3, 3)).astype(np.float32)
    inputs['lame_lambda'][:, 1] = 1.25
    inputs['reference_volume'][:, 1] = .375
    inputs['node_index'][:, 1, 1] = np.arange(nenv) % 4
    inputs['neighbor_valid'][::3, 0, 0] = False
    result = check(inputs)
    assert result.grid_force.any()
    np.testing.assert_array_equal(result.slot_force[::3, 0, 0], 0)


@pytest.mark.simulator
def test_isolation(check):
    inputs = _kernel_inputs(129)
    inputs['reference_axes'][0, 0, 1] = [1, 0, 0]
    inputs['reference_axes'][1, 0, 0] = np.nan
    inputs['expansion_coefficient'][2:4, 0, 2] = [-.25, -.5]
    inputs['expansion_coefficient'][4, 0, 0] = np.inf
    inputs['temperature'][5, 0] = np.nan
    inputs['deformation_gradient'][6, 0, 0, 0] = -1
    inputs['lame_lambda'][7, 0] = np.inf
    inputs['shear_modulus'][8, 0] = np.nan
    inputs['reference_volume'][9:11, 0] = [0, np.inf]
    inputs['particle_valid'][11, 0] = False
    inputs['reference_axes'][11, 0] = 0
    inputs['expansion_coefficient'][11, 0] = -1
    inputs['node_index'][:12, 0] = -1
    inputs['weight_gradient'][:12, 0] = np.nan
    result = check(inputs)
    assert not result.valid[:12, 0].any() and result.valid[:, 1].all()


@pytest.mark.simulator
def test_kernel_empty_support(check):
    inputs = _kernel_inputs(1)
    inputs['neighbor_valid'][..., :3] = False
    inputs['weight_gradient'][..., 3, :] = 0
    inputs['node_index'].fill(99)
    result = check(inputs)
    assert result.tau.any()
    np.testing.assert_array_equal(result.slot_force, 0)
    np.testing.assert_array_equal(result.grid_force, 0)


@pytest.mark.simulator
def test_temperature_history(check):
    inputs = _kernel_inputs(7)
    for frame, temperature in enumerate((25, 20, 15)):
        inputs['temperature'].fill(temperature)
        result = check(inputs, frame)
        assert (np.sign(result.tau[..., 0, 0]) == np.sign(20 - temperature)).all()


@pytest.mark.simulator
def test_nki_active_index():
    from neuron_sim.mpm.thermal.mpm_aniso_expansion import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _kernel_inputs(1)
    inputs['node_index'][0, 1, 0] = -1
    with pytest.raises(IndexError, match='active node index outside grid'), simulator_only():
        device.run(**inputs)
