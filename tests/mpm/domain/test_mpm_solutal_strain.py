"""Independent spatial constitutive law, uniaxial solution and energy derivatives.

Two-level float32 checks of the dynamic solutal split and all particle/grid outputs.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_solutal_strain.reference import mpm_solutal_strain
from neuron_sim.mpm.domain.mpm_species_transport.reference import run as transport


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _data(dtype, environments=1, particles=1):
    shape = (environments, particles)

    def tiled(value, kind=dtype):
        return np.broadcast_to(np.asarray(value, dtype=kind), shape + np.shape(value)).copy()

    return dict(deformation_gradient=tiled(np.eye(3)), concentration=tiled(0.75),
                reference_concentration=tiled(0.25), material=tiled(0, np.int32),
                expansion_coefficient=np.array([2, -1, 0], dtype=dtype),
                reference_volume=tiled(0.5), lame_lambda=tiled(2), shear_modulus=tiled(1),
                node_index=tiled([1, 0, 1, 2], np.int32),
                weight_gradient=tiled([[1, 0, -1], [0, 0.5, 1], [-0.5, -1, 0], [-0.5, 0.5, 0]]),
                particle_valid=tiled(True, bool), neighbor_valid=tiled([True] * 4, bool), nnode=4)


def _reference_check(actual, expected, dtype, magnitude=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    scale = abs(expected) if magnitude is None else magnitude
    error = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    peak = error.max(initial=0)
    assert peak <= 1
    return peak


@pytest.mark.parametrize('fraction, stretch', [(0.125, 0.75), (0.25, 1), (0.625, 1.75)])
def test_free_rotated(dtype, fraction, stretch):
    data = _data(dtype)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    data['concentration'].fill(fraction)
    data['deformation_gradient'][:] = stretch * rotation
    result = mpm_solutal_strain(**data)
    assert result.valid.all()
    np.testing.assert_array_equal(result.free_gradient[0, 0], stretch * np.eye(3))
    np.testing.assert_array_equal(result.elastic_gradient[0, 0], rotation)
    np.testing.assert_array_equal(result.free_ratio, stretch**3)
    np.testing.assert_array_equal(result.elastic_ratio, 1)
    for field in (result.piola, result.tau, result.cauchy, result.energy, result.slot_force, result.grid_force):
        np.testing.assert_array_equal(field, 0)


def test_constrained_return_to_reference(dtype):
    data = _data(dtype)
    reference = data['reference_concentration']
    reference.fill(0.375)
    for fraction, stretch in [(0.875, 2), (0.625, 1.5), (0.375, 1), (0.125, 0.5)]:
        data['concentration'].fill(fraction)
        result = mpm_solutal_strain(**data)
        np.testing.assert_array_equal(reference, 0.375)
        np.testing.assert_array_equal(data['concentration'], fraction)
        assert result.valid.all()
        strain = (stretch**-2 - 1) / 2
        pressure = -8 * strain / stretch**2
        _reference_check(result.cauchy[0, 0], -pressure * np.eye(3), dtype)
        _reference_check(result.energy, [[6 * strain**2]], dtype)
        np.testing.assert_array_equal(result.free_ratio, stretch**3)
        if fraction == 0.375:
            np.testing.assert_array_equal(result.grid_force, 0)
            np.testing.assert_array_equal(result.energy, 0)


@pytest.mark.parametrize('axial', [0.75, 1.25])
@pytest.mark.parametrize('mode', ['coupled', 'zero_beta', 'absent'])
def test_uniaxial(dtype, axial, mode):
    data = _data(dtype)
    stretch = 2 if mode == 'coupled' else 1
    if mode == 'zero_beta':
        data['material'].fill(2)
    if mode == 'absent':
        data.update(species_present=False, concentration=np.nan, reference_concentration=np.nan,
                    expansion_coefficient=[])
    data['deformation_gradient'][:] = stretch * np.diag([axial, 1, 1])
    result = mpm_solutal_strain(**data)
    assert result.valid.all()
    strain = (axial**2 - 1) / 2
    piola = np.diag([4 * axial, 2, 2]) * strain / stretch
    tau = np.diag([4 * axial**2, 2, 2]) * strain
    np.testing.assert_array_equal(result.energy, strain**2)
    np.testing.assert_array_equal(result.piola[0, 0], piola)
    np.testing.assert_array_equal(result.tau[0, 0], tau)
    _reference_check(result.cauchy[0, 0], tau / (stretch**3 * axial), dtype)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_grid(dtype, environments):
    data = _data(dtype, environments, 4)
    rng = np.random.default_rng(72)
    shape = data['material'].shape
    data['material'][:] = (np.arange(environments)[:, None] + np.arange(4)) % 3
    data['expansion_coefficient'][:] = [0.31, -0.24, 0]
    for name, low, high in [('concentration', 0.1, 0.9), ('reference_concentration', 0.2, 0.7),
                            ('reference_volume', 0.2, 0.8), ('lame_lambda', 0.3, 0.8),
                            ('shear_modulus', 0.2, 0.6)]:
        data[name][:] = rng.uniform(low, high, shape)
    data['deformation_gradient'] += rng.uniform(-0.12, 0.12, (*shape, 3, 3)).astype(dtype)
    data['neighbor_valid'][::2, 1, 2] = False
    data['node_index'][::2, 1, 2] = -1
    data['weight_gradient'][:, 2, 3] = 0
    data['node_index'][:, 2, 3] = 99
    result = mpm_solutal_strain(**data)
    np.testing.assert_array_equal(result.valid, np.ones(shape, bool), strict=True)
    grid = np.zeros((environments, 4, 3))
    scale = np.zeros_like(grid)
    slots = np.zeros(data['weight_gradient'].shape)
    peak = 0.0
    for index in np.ndindex(shape):
        total = data['deformation_gradient'][index].astype(float)
        beta = float(data['expansion_coefficient'][data['material'][index]])
        delta = float(data['concentration'][index]) - float(data['reference_concentration'][index])
        free = np.diag([1 + beta * delta] * 3)
        elastic = np.linalg.solve(free.T, total.T).T
        initial = float(data['reference_volume'][index])
        spatial = (elastic @ elastic.T - np.eye(3)) / 2
        stress = (float(data['lame_lambda'][index]) * spatial.trace() * np.eye(3)
                  + 2 * float(data['shear_modulus'][index]) * spatial)
        tau = stress @ elastic @ elastic.T
        ratio = np.linalg.det(total)
        expected = dict(free_gradient=free, elastic_gradient=elastic, free_ratio=np.linalg.det(free),
                        elastic_ratio=np.linalg.det(elastic), volume_ratio=ratio, volume=initial * ratio,
                        piola=np.linalg.solve(total, tau.T).T, tau=tau, cauchy=tau / ratio,
                        energy=initial * np.sum(stress * spatial) / 2)
        for name, value in expected.items():
            field = getattr(result, name)
            assert field.shape == shape + np.shape(value)
            peak = max(peak, _reference_check(field[index], value, dtype))
        for slot, node in enumerate(data['node_index'][index]):
            direction = data['weight_gradient'][index][slot].astype(float)
            if data['neighbor_valid'][index][slot] and direction.any():
                force = -initial * tau @ direction
                slots[index][slot] = force
                grid[index[0], node] += force
                scale[index[0], node] += abs(force)
    peak = max(peak, _reference_check(result.slot_force, slots, dtype),
               _reference_check(result.grid_force, grid, dtype, scale))
    np.testing.assert_array_equal(result.grid_force[:, 3], 0)


@pytest.mark.parametrize('material, stretch', [(0, 2), (1, 0.5)])
def test_energy_gradient(dtype, material, stretch):
    data = _data(dtype)
    data['material'].fill(material)
    total = stretch * np.array([[1.25, 0.25, 0], [0, 1, -0.25], [0.125, 0, 0.75]])
    data['deformation_gradient'][:] = total
    result = mpm_solutal_strain(**data)

    def energy(matrix):
        metric = matrix.T @ matrix / stretch**2 - np.eye(3)
        return (metric.trace()**2 + np.sum(metric**2)) / 8

    def derivative(direction):
        step = 1 / 16
        samples = [energy(total + offset * step * direction) for offset in (-2, -1, 1, 2)]
        return (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * step)

    np.testing.assert_array_equal(result.energy, energy(total))
    gradient = np.array([derivative(axis) for axis in np.eye(9).reshape(9, 3, 3)]).reshape(3, 3)
    np.testing.assert_array_equal(0.5 * result.piola[0, 0], gradient)
    for slot, direction in enumerate(data['weight_gradient'][0, 0]):
        force = [-derivative(np.outer(axis, direction) @ total) for axis in np.eye(3)]
        np.testing.assert_array_equal(result.slot_force[0, 0, slot], force)


def test_invalid_isolation(dtype):
    data = _data(dtype, 129, 19)
    data['concentration'][0, :4] = [-0.1, 1.1, np.nan, np.inf]
    data['reference_concentration'][0, 4:7] = [-0.2, 1.2, np.nan]
    data['material'][0, 7:10] = [-1, 4, 2]
    data['expansion_coefficient'] = [2, -2, np.inf, np.finfo(dtype).max]
    data['material'][0, 10] = 1
    data['deformation_gradient'][0, 11:14, 0, 0] = [-1, 0, np.nan]
    data['reference_volume'][0, 14] = -1
    data['particle_valid'][0, 15] = False
    data['material'][0, 16:] = [1, 3, 1]
    data['concentration'][0, 16] = 0.875
    data['concentration'][0, 18] = 0.5
    data['deformation_gradient'][0, 18, 0, 0] = np.finfo(dtype).max / 2
    data['node_index'][0] = -1
    data['concentration'][1, :2] = [0, 1]
    valid = np.ones_like(data['particle_valid'])
    valid[0] = False
    with np.errstate(all='raise'):
        result = mpm_solutal_strain(**data)
    np.testing.assert_array_equal(result.valid, valid, strict=True)
    for field in result[:-1]:
        np.testing.assert_array_equal(field[0], 0)
    np.testing.assert_array_equal(result.free_ratio[1, :2], [0.5**3, 2.5**3])
    assert (result.energy[1:] > 0).all()


def test_no_support_and_bad_node(dtype):
    data = _data(dtype)
    data['node_index'].fill(-1)
    with pytest.raises(IndexError):
        mpm_solutal_strain(**data)
    data['neighbor_valid'].fill(False)
    result = mpm_solutal_strain(**data)
    assert result.valid.all() and result.energy.item() > 0
    np.testing.assert_array_equal(result.grid_force, 0)
    np.testing.assert_array_equal(result.slot_force, 0)


def test_transport_fraction(dtype):
    data = _data(dtype, particles=2)
    initial = np.array([[0.75, 0.25]], dtype=dtype)
    updated = transport(np.ones_like(initial), initial, data['material'], data['particle_valid'],
                        np.array([[[0], [1]]]), np.ones((1, 2, 1), dtype), np.ones((1, 2, 1), bool),
                        (2, 1, 1), 0.25, 1)
    data.update(concentration=updated.particle_fraction, reference_concentration=initial)
    result = mpm_solutal_strain(**data)
    np.testing.assert_array_equal(result.free_ratio, [[0.75**3, 1.25**3]])
    np.testing.assert_array_equal(initial, [[0.75, 0.25]])


def _inputs(case, nenv):
    shape = (nenv, 4)

    def tiled(value, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (*shape, *np.shape(value))).copy()

    deformation = tiled(np.eye(3))
    current, reference = tiled(.75), tiled(.25)
    material = tiled(0, np.int32)
    table = np.array([.5, -.5, 0, 2], np.float32)
    volume, lame, shear = tiled(.5), tiled(1.), tiled(.75)
    nodes = tiled([0, 1, 2], np.int32)
    gradient = tiled([[1, -.5, .25], [-.25, 1, .5], [-.75, -.5, -.75]])
    valid, present = tiled(True, bool), tiled(True, bool)
    neighbors = tiled([True] * 3, bool)
    if case == 'free':
        material[:] = [0, 1, 2, 3]
        deformation[:] = np.array([1.25, .75, 1, 2], np.float32)[:, None, None] * np.array(
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    elif case == 'uncoupled':
        deformation[..., 0, 0] = 1.25
        material[:] = [2, -1, 2, 4]
        present[:, 1::2] = False
        current[:, 1::2] = np.nan
        reference[:, 1::2] = np.inf
    elif case == 'materials':
        material[:] = (np.arange(nenv)[:, None] + np.arange(4)) % 4
        lame[:] = [.25, 1., .75, .5]
        shear[:] = [.5, .25, .75, 1.]
        volume[:] = [.25, .5, .125, .75]
        deformation[..., 1, 0] = .1875
        deformation[..., 2, 2] = 1.125
    elif case == 'overlap':
        nodes[:] = 1
        nodes[:, 2:, 2] = np.arange(nenv)[:, None] % 3
        gradient[:, :, 1] *= .5
        deformation[..., 0, 2] = np.arange(nenv)[:, None] / 256
        deformation[..., 2, 1] = -.125
    elif case == 'unsupported':
        neighbors.fill(False)
        nodes.fill(-1)
        gradient.fill(np.nan)
    elif case == 'invalid':
        table[1] = np.inf
        current[0] = [-.25, 1.25, np.nan, np.inf]
        reference[1] = [-.25, 1.25, np.nan, np.inf]
        material[2] = [-1, 4, 1, 3]
        current[2, 3], reference[2, 3] = .125, .875
        deformation[3, :3, 0, 0] = [-1, 0, np.nan]
        valid[3, 3] = False
        volume[4, :2] = [-1, np.inf]
        lame[4, 2], shear[4, 3] = np.nan, np.inf
        nodes[:5] = -1
        gradient[:5] = np.nan
        current[5, :2] = [0, 1]
        neighbors[5, :, 1] = False
        gradient[5, :, 1] = np.nan
    elif case == 'random':
        rng = np.random.default_rng(172)
        deformation += rng.uniform(-.12, .12, deformation.shape).astype(np.float32)
        current[:] = rng.uniform(.1, .9, shape)
        reference[:] = rng.uniform(.2, .7, shape)
        table[:] = [.18, -.15, .02, .25]
        material[:] = rng.integers(0, 4, shape)
        nodes[:] = rng.integers(0, 4, nodes.shape)
        gradient[:] = rng.uniform(-1, 1, gradient.shape)
        neighbors[:] = rng.random(nodes.shape) > .2
        valid[:] = rng.random(shape) > .15
        present[:] = rng.random(shape) > .3
    return dict(deformation_gradient=deformation, concentration=current, reference_concentration=reference,
                material=material, expansion_coefficient=table, reference_volume=volume, lame_lambda=lame,
                shear_modulus=shear, node_index=nodes, weight_gradient=gradient, particle_valid=valid,
                neighbor_valid=neighbors, nnode=4, species_present=present)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.mpm.domain.mpm_solutal_strain import kernel
    from neuron_sim.runtime.conv import CAPACITY

    built = kernel.build(nparticle=4, nneighbor=3, nnode=4, nmaterial=4)
    assert 0 < built.sbuf_peak <= CAPACITY
    assert built.instructions['DMA'] == len(built.reads) + len(built.writes)
    return built


def _execute(program, level, data, expected, folder):
    from neuron_sim.mpm.domain.mpm_solutal_strain import kernel
    from tests.support.kernel_contract_checks import simulator_only

    nenv = len(data['particle_valid'])
    inputs = SimpleNamespace(nenv=nenv, **data)
    inputs.expansion_coefficient = np.broadcast_to(data['expansion_coefficient'], (nenv, 4))
    batches = []
    for batch, args in enumerate(program.batches(inputs)):
        if level == 'nki':
            with simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            target = folder / str(batch)
            target.mkdir(parents=True)
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(target), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    fields = []
    for chunks, ref in zip(zip(*batches, strict=True), expected, strict=True):
        physical = np.concatenate(chunks).reshape(-1, *ref.shape[1:])
        np.testing.assert_array_equal(physical[nenv:], np.broadcast_to(physical[0], physical[nenv:].shape))
        fields.append(physical[:nenv])
    return kernel.SolutalStrainResult(*fields)


def _kernel_check(data, actual, expected):
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.valid, expected.valid)
    magnitude = np.zeros_like(expected.grid_force, dtype=np.float64)
    slots = np.nonzero(np.any(expected.slot_force != 0, axis=-1))
    np.add.at(magnitude, (slots[0], data['node_index'][slots]), abs(expected.slot_force[slots]))
    assert not np.any(actual.slot_force[~data['neighbor_valid']])
    assert not np.any(actual.grid_force[magnitude == 0])
    for name, value, ref in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert value.dtype == ref.dtype == np.float32 and value.shape == ref.shape
        if name != 'grid_force':
            assert not np.any(value[~expected.valid])
        scale = magnitude if name == 'grid_force' else abs(ref.astype(float))
        error = abs(value.astype(float) - ref)
        fraction = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert fraction.max() <= 1, (name, np.unravel_index(fraction.argmax(), ref.shape))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('free', 1), ('constrained', 7), ('uncoupled', 7), ('materials', 7),
                                       ('overlap', 129), ('unsupported', 1), ('invalid', 129), ('random', 129)])
def test_response(case, nenv, level, program, tmp_path, monkeypatch):
    data = _inputs(case, nenv)
    original = data['reference_concentration'].copy()
    for step in range(3 if case == 'constrained' else 1):
        if step:
            data['concentration'].fill(.125 if step == 1 else .25)
        expected = mpm_solutal_strain(**data)
        actual = _execute(program, level, data, expected, tmp_path / str(step))
        _kernel_check(data, actual, expected)
        np.testing.assert_array_equal(data['reference_concentration'], original)
        if case == 'free' or step == 2:
            for field in actual[6:-1]:
                np.testing.assert_array_equal(field, 0)
        if case == 'constrained' and step < 2:
            assert np.all(actual.cauchy[..., 0, 0] * (-1 if step == 0 else 1) > 0)
        if case == 'invalid':
            assert not actual.valid[:5].any() and actual.valid[5:].all()
            current = data['concentration']
            boundary = (current == 0) | (current == 1) | (data['deformation_gradient'][..., 0, 0] == 0)
            assert boundary.sum() <= .01 * actual.valid.size


@pytest.mark.simulator
def test_nki_broadcast_and_index():
    from neuron_sim.mpm.domain.mpm_solutal_strain import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs('materials', 7)
    data.update(concentration=.625, reference_concentration=.375, reference_volume=.5, species_present=True)
    with simulator_only():
        actual = kernel.run(**data)
    assert actual.valid.dtype == bool
    _kernel_check(data, actual, mpm_solutal_strain(**data))
    data['node_index'][0, 1, 0] = 4
    with pytest.raises(IndexError, match='active node'):
        kernel.run(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('empty', [False, True])
def test_nki_material_storage(empty):
    from neuron_sim.mpm.domain.mpm_solutal_strain import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs('uncoupled', 1)
    data['material'] = np.array([[2**32, 2**32 + 1, 2, 0]], dtype=np.uint64)
    if empty:
        data['expansion_coefficient'] = np.empty(0, np.float32)
    with simulator_only():
        actual = kernel.run(**data)
    _kernel_check(data, actual, mpm_solutal_strain(**data))
