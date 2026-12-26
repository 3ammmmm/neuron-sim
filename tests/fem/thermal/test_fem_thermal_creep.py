"""Independent affine element solves and degree-two face quadrature.

Check every thermal creep port in NKI and compiled trn2 simulation.
"""

from inspect import signature
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_thermal_creep.static import BINDING, STAGES
from neuron_sim.fem.thermal.fem_thermal_creep.reference import FemThermalCreep, fem_thermal_creep
from neuron_sim.fem.thermal.fem_thermal_creep.reference import fem_thermal_creep as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


def mesh(dtype, count=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]], dtype)
    current = np.tile(reference, (count, 1, 1))
    index = np.arange(count)
    current[:, 1, 0] += (index % 5 + 1) / 16
    current[:, 3, 0] = (index % 7 + 1) / 8
    current[:, 4, 1] = -0.5
    history = np.zeros((count, 2, 3, 3), dtype)
    history[:, :, 0, 1] = history[:, :, 1, 0] = [0.125, -0.0625]
    temperature = np.array([8, 9, 11, 6, 18], dtype) + (index[:, None] % 3 - 1).astype(dtype) * 3
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3], [2, 0, 1, 4]]), current=current,
                creep_strain=history, temperature=temperature, capacity=np.array([0, 2, 3, 1, 4], dtype),
                material_id=np.array([1, 0]), thresholds=np.array([10, 13], dtype),
                parameters=np.array([[[3, 2, .25], [4, 3, .5], [6, 2, .75]],
                                     [[2, 1, .5], [3, 4, .25], [5, 3, .125]]], dtype),
                fraction=np.array([.75, .25], dtype), faces=np.array([[0, 1, 3], [4, 1, 0]]),
                ambient=np.array([20, 3], dtype), coefficient=np.array([2, 1], dtype), dt=.25, substeps=3,
                valid=np.column_stack((index % 4 != 3, index % 5 != 4)),
                fixed=np.array([True, False, False, False, False]),
                insulated=np.column_stack((index % 6 == 5, index % 7 == 6)))


def element(data, env, elem, band):
    nodes = data['tets'][elem]
    basis = np.column_stack((np.ones(4), data['reference'][nodes]))
    volume = abs(np.linalg.det(basis)) / 6
    gradient = np.linalg.solve(basis, data['current'][env, nodes])[1:].T
    strain = (gradient + gradient.T) / 2 - np.eye(3)
    history = data['creep_strain'][env, elem].astype(float)
    if not data['valid'][env, elem]:
        return history, np.zeros((3, 3)), np.zeros((3, 3)), 0., np.zeros((4, 3))
    bulk, shear, mobility = data['parameters'][data['material_id'][elem], band].astype(float)
    work = 0.
    for _ in range(data['substeps']):
        elastic = strain - history
        driver = 2 * shear * (elastic - np.eye(3) * elastic.trace() / 3)
        rate = mobility * driver
        work += volume * np.sum(driver * rate) * data['dt'] / data['substeps']
        history += rate * data['dt'] / data['substeps']
    elastic = strain - history
    stress = 2 * shear * elastic + (bulk - 2 * shear / 3) * elastic.trace() * np.eye(3)
    forces = -volume * np.linalg.inv(basis)[1:].T @ stress.T
    return history, elastic, stress, work, forces


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    data = mesh(dtype, count)
    original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = fem_thermal_creep(**data)
    for key, value in original.items():
        np.testing.assert_array_equal(data[key], value)
    for env in range(count):
        old = data['temperature'][env].astype(float)
        recovered = np.zeros(5)
        force = np.zeros((5, 3))
        for elem, nodes in enumerate(data['tets']):
            mean = sum(old[nodes]) / 4
            band = int(mean >= 10) + int(mean >= 13)
            assert result.band[env, elem] == band
            check(result.element_temperature[env, elem], mean, dtype)
            history, elastic, stress, work, local = element(data, env, elem, band)
            check(result.creep_strain[env, elem], history, dtype)
            check(result.elastic_strain[env, elem], elastic, dtype)
            check(result.stress[env, elem], stress, dtype)
            check(result.dissipation[env, elem], work, dtype)
            check(result.element_force[env, elem], local, dtype)
            heat = work * float(data['fraction'][elem])
            check(result.element_heat[env, elem], heat, dtype)
            recovered[nodes] += heat / 4
            force[nodes] += local
        check(result.nodal_force[env], force, dtype)
        check(result.creep_heat[env], recovered, dtype)
        surface = np.zeros(5)
        for face, nodes in enumerate(data['faces']):
            points = data['current'][env, nodes].astype(float)
            edges = points[1:] - points[0]
            area = np.sqrt(np.linalg.det(edges @ edges.T)) / 2
            check(result.area[env, face], area, dtype)
            total = 0.
            if not data['insulated'][env, face]:
                for pair in (nodes[[0, 1]], nodes[[1, 2]], nodes[[2, 0]]):
                    delta = data['ambient'][face] - old[pair].mean()
                    packet = area / 3 * delta * data['coefficient'][face] * data['dt']
                    surface[pair] += packet / 2
                    total += packet
            check(result.face_heat[env, face], total, dtype)
        net = recovered + surface
        updated = old.copy()
        updated[1:] += net[1:] / data['capacity'][1:]
        check(result.surface_heat[env], surface, dtype)
        check(result.nodal_heat[env], net, dtype)
        check(result.environment_heat[env], -surface.sum(), dtype)
        check(result.support_heat[env], np.where(data['fixed'], net, 0), dtype)
        check(result.temperature[env], updated, dtype)
        assert result.temperature[env, 0] == old[0]


def shear_case(dtype):
    data = mesh(dtype)
    data['current'][0] = data['reference']
    data['current'][0, 3, 0] = 1
    data['creep_strain'].fill(0)
    data['temperature'].fill(9)
    data.update(valid=[True, False], material_id=[0, 1], insulated=True, capacity=1 / 128,
                fixed=False, fraction=1, substeps=1)
    return data


@pytest.mark.parametrize('substeps', [1, 4])
@pytest.mark.parametrize('fraction', [0., .5, 1.])
def test_isothermal_recurrence(dtype, substeps, fraction):
    data = shear_case(dtype)
    data.update(substeps=substeps, fraction=fraction, fixed=True, capacity=0)
    result = fem_thermal_creep(**data)
    decay = 1 - .25 / substeps
    work = sum(decay ** (2 * step) for step in range(substeps)) / (12 * substeps)
    check(result.creep_strain[0, 0, 0, 2], .5 * (1 - decay**substeps), dtype)
    check(result.stress[0, 0, 0, 2], 2 * decay**substeps, dtype)
    check(result.dissipation[0, 0], work, dtype)
    check(result.support_heat[0], np.array([1, 1, 1, 1, 0]) * fraction * work / 4, dtype)
    np.testing.assert_array_equal(result.temperature, data['temperature'])


def test_old_temperature_then_unload(dtype):
    data = shear_case(dtype)
    first = fem_thermal_creep(**data)
    check(first.temperature[0, :4], 9 + 128 / 48, dtype)
    assert first.band[0, 0] == 0
    assert first.creep_strain[0, 0, 0, 2] == .125
    data.update(temperature=first.temperature, creep_strain=first.creep_strain, fraction=0)
    data['current'][0] = data['reference']
    second = fem_thermal_creep(**data)
    assert second.band[0, 0] == 1
    assert second.creep_strain[0, 0, 0, 2] == .03125
    assert second.stress[0, 0, 0, 2] == -.1875
    check(second.dissipation[0, 0], 2 * .75 * .09375 / 6, dtype)
    np.testing.assert_array_equal(second.temperature, first.temperature)
    np.testing.assert_array_equal(second.nodal_heat, 0)


def test_energy_balance(dtype):
    data = shear_case(dtype)
    data.update(insulated=[False, True], capacity=.25, fraction=.75, ambient=3,
                fixed=[True, False, False, False, False])
    result = fem_thermal_creep(**data)
    stored = .25 * (result.temperature - data['temperature']).sum()
    assert result.environment_heat[0] == 1.5
    assert result.support_heat.sum() == -.5 + 1 / 64
    assert stored + result.support_heat.sum() + result.environment_heat[0] == 1 / 16


def test_convection_crossing(dtype):
    data = shear_case(dtype)
    data.update(insulated=[False, True], capacity=.25, fraction=0, ambient=21)
    result = fem_thermal_creep(**data)
    np.testing.assert_array_equal(result.temperature, [[13, 13, 9, 13, 9]])
    assert result.band[0, 0] == 0
    assert result.stress[0, 0, 0, 2] == 1.5
    assert result.environment_heat[0] == -3
    assert result.dissipation[0, 0] > 0


@pytest.mark.parametrize('field,value', [('dt', 0), ('valid', False)])
def test_frozen(dtype, field, value):
    data = mesh(dtype, 7)
    data.update(insulated=True, **{field: value})
    result = fem_thermal_creep(**data)
    np.testing.assert_array_equal(result.creep_strain, data['creep_strain'])
    np.testing.assert_array_equal(result.temperature, data['temperature'])
    np.testing.assert_array_equal(result.dissipation, 0)
    if field == 'valid':
        np.testing.assert_array_equal(result.stress, 0)
    else:
        assert result.stress.any()


@pytest.mark.parametrize('field,value', [('thresholds', [13, 10]), ('parameters', [[[1, 2, 3]]]),
                                         ('material_id', [-1, 0]), ('fraction', 1.01), ('fraction', -.1),
                                         ('capacity', 0), ('faces', np.array([[0, 1, 2]]))])
def test_invalid(field, value):
    data = mesh(np.float64)
    data[field] = value
    with pytest.raises(ValueError):
        fem_thermal_creep(**data)


def test_ports():
    assert STAGES == ()
    assert BINDING.segment == fem_thermal_creep.__name__
    assert BINDING.reads == tuple(signature(fem_thermal_creep).parameters)
    assert BINDING.writes == FemThermalCreep._fields


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 2], [0, 0, -1], [1, 2, 3]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)
FACES = np.array([[0, 1, 3], [4, 1, 0], [2, 3, 1]], np.int32)
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_thermal_creep import kernel as device
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    def prepare(inputs, faces, steps):
        program = device.build(REFERENCE, TETS, faces, inputs['parameters'].shape, steps)
        assert program.sbuf_peak <= CAPACITY
        if request.param == 'nki':
            def simulate(**values):
                with simulator_only():
                    return program.run(**values)
            return simulate

        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compile_trn2 = compiled_support.namespace()['compile_trn2']

        def compiled(*args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        monkeypatch.setattr(program, 'simulate_batch', compiled)
        return program.run
    return prepare


def _inputs(count):
    index = np.arange(count)
    current = np.tile(REFERENCE, (count, 1, 1))
    current[:, 1, 0] += (1 + index % 5) / 16
    current[:, 2, 0] = -.25
    current[:, 3, 1] = (1 + index % 4) / 8
    history = np.zeros((count, 2, 3, 3), np.float32)
    history[:, :, 0, 2] = history[:, :, 2, 0] = [.125, -.0625]
    temperature = np.array([7, 8, 9, 6, 15, 12], np.float32) + (index[:, None] % 3).astype(np.float32) * 3
    return dict(current=current, creep_strain=history, temperature=temperature, capacity=[0, 1, 2, 3, 4, 1],
                material_id=np.array([1, 0]), thresholds=np.array([9, 13], np.float32),
                parameters=np.array([[[2, 1, .5], [5, 3, .25], [7, 2, .125]],
                                     [[4, 2, .25], [3, 1, .125], [6, 3, .5]]], np.float32),
                fraction=[.25, .875], ambient=[18, 4, 13], coefficient=[2, 1, .5], dt=.25,
                valid=np.column_stack((index % 5 != 4, index % 4 != 3)),
                fixed=np.array([True, False, False, False, False, False]),
                insulated=np.column_stack((index % 4 == 1, index % 5 == 2, index % 3 == 2)))


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    near = np.zeros(expected.band.shape, bool)
    for threshold in inputs['thresholds']:
        near |= abs(expected.element_temperature - threshold) < LIMIT * (1 + abs(threshold))
    assert near.sum() <= .01 * near.size
    maximum = (0., '', 0.)
    for name, result, reference in zip(actual._fields, actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        if name == 'band':
            np.testing.assert_array_equal(result, reference)
        elif result.size:
            assert np.isfinite(result).all(), name
            error = abs(result.astype(float) - reference)
            ratio = error / (LIMIT * (1 + abs(reference.astype(float))))
            assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
            maximum = max(maximum, (float(ratio.max()), name, float(error.max())))
    unchanged = inputs['fixed'] | (expected.nodal_heat == 0)
    frozen = np.all(expected.creep_strain == inputs['creep_strain'], axis=(-2, -1))
    for name, mask in [('temperature', unchanged), ('creep_strain', frozen)]:
        np.testing.assert_array_equal(getattr(actual, name)[mask].view('u4'), inputs[name][mask].view('u4'))
    for name in ('stress', 'elastic_strain', 'element_force', 'dissipation', 'element_heat'):
        np.testing.assert_array_equal(getattr(actual, name)[~inputs['valid']], 0)
    np.testing.assert_array_equal(actual.face_heat[inputs['insulated']], 0)
    np.testing.assert_array_equal(actual.support_heat[:, ~inputs['fixed']], 0)


@pytest.mark.parametrize('mode,count', [('shared', 7), ('tail', 129), ('no_recovery', 1), ('frozen', 5),
                                        ('no_surface', 3), ('zero_time', 1), ('spherical', 3), ('single_band', 9)])
def test_frame(launch, mode, count):
    inputs = _inputs(count)
    faces, steps = FACES, 3
    if mode == 'tail':
        inputs['temperature'][-1, :4] = 13
    elif mode == 'no_recovery':
        inputs['fraction'] = 0
    elif mode == 'frozen':
        inputs['valid'][:] = False
    elif mode == 'no_surface':
        faces = FACES[:0]
        inputs.update(ambient=[], coefficient=[], insulated=inputs['insulated'][:, :0])
    elif mode == 'zero_time':
        inputs['dt'] = 0
    elif mode == 'spherical':
        inputs['current'][:] = REFERENCE * np.float32(1.375)
        inputs['creep_strain'].fill(0)
        inputs['insulated'][:] = True
    elif mode == 'single_band':
        inputs['thresholds'] = np.empty(0, np.float32)
        inputs['parameters'] = inputs['parameters'][:, :1]
        inputs['parameters'][0, :, 2] = 0
        steps = 1
    expected = numpy_ref(REFERENCE, TETS, faces=faces, substeps=steps, **inputs)
    actual = launch(inputs, faces, steps)(**inputs)
    _check(actual, expected, inputs)
    if mode == 'tail':
        assert actual.band[-1, 0] == 2
    elif mode == 'no_recovery':
        assert np.all(actual.dissipation > 0)
        np.testing.assert_array_equal(actual.creep_heat, 0)
        np.testing.assert_array_equal(actual.nodal_heat, actual.surface_heat)
    elif mode == 'frozen':
        assert np.any(actual.surface_heat != 0)
    elif mode in ('zero_time', 'spherical'):
        np.testing.assert_array_equal(actual.dissipation, 0)


def test_load_unload(launch):
    inputs = _inputs(7)
    inputs.update(ambient=30, coefficient=3, dt=.5)
    inputs['temperature'].fill(8.75)
    run = launch(inputs, FACES, 2)
    old = {name: value.copy() for name, value in inputs.items() if isinstance(value, np.ndarray)}
    first = numpy_ref(REFERENCE, TETS, faces=FACES, substeps=2, **inputs)
    loaded = run(**inputs)
    _check(loaded, first, inputs)
    for name, value in old.items():
        np.testing.assert_array_equal(inputs[name], value)
    assert np.all(loaded.band == 0) and np.any(loaded.creep_heat > 0)
    inputs.update(current=np.tile(REFERENCE, (7, 1, 1)), material_id=np.array([0, 1]),
                  temperature=loaded.temperature, creep_strain=loaded.creep_strain, ambient=6)
    reference_inputs = dict(inputs, temperature=first.temperature, creep_strain=first.creep_strain)
    second = numpy_ref(REFERENCE, TETS, faces=FACES, substeps=2, **reference_inputs)
    unloaded = run(**inputs)
    _check(unloaded, second, inputs)
    assert np.any(unloaded.band != loaded.band)
    assert np.any(unloaded.stress != 0) and np.any(unloaded.dissipation > 0)
