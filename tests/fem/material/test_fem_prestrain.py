"""Compare both physical execution paths against the independent float32 reference."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_prestrain.reference import directional_prestrain, fem_prestrain
from neuron_sim.fem.material.fem_prestrain.reference import fem_prestrain as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def unit(dtype):
    return np.eye(4, 3, k=-1, dtype=dtype)


def check(actual, expected):
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(np.asarray(expected, dtype=float)))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, ratio


def single(unit, current, mapping, fixed=True):
    dtype = unit.dtype
    result = fem_prestrain(unit, np.arange(4)[None], current, mapping[None],
                           np.array([2], dtype), np.array([3], dtype), fixed)
    assert result.valid.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, [True])
    assert all(field.dtype == dtype for field in result[1:])
    return result


def test_identity_shear(unit, dtype):
    current = unit.copy()
    current[2, 0] = 0.5
    result = single(unit, current[None], np.eye(3, dtype=dtype), False)
    check(result.elastic_gradient[0, 0], current[1:].T)
    check(result.elastic_strain[0, 0], [[0, .25, 0], [.25, .125, 0], [0, 0, 0]])
    check(result.second_piola[0, 0], [[.25, 1.5, 0], [1.5, 1, 0], [0, 0, .25]])
    stress = np.array([[1, 2, 0], [1.5, 1, 0], [0, 0, .25]])
    check(result.first_piola[0, 0], stress)
    check(result.energy, .4375 / 6)
    check(result.nodal_force[0], np.vstack((stress.sum(axis=1), -stress.T)) / 6)
    np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('rotate', [False, True])
def test_free_mapping_order(unit, dtype, rotate):
    mapping = np.array([[1, .5, 0], [0, 2, .25], [0, 0, 1]], dtype)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype) if rotate else np.eye(3, dtype=dtype)
    current = unit @ mapping.T @ rotation.T + 3
    result = single(unit, current[None], mapping)
    np.testing.assert_array_equal(result.elastic_gradient[0, 0], rotation)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def test_restrained_stretch(unit, dtype):
    mapping = directional_prestrain(np.array([[-3, 0, 0]], dtype), np.array([2], dtype))
    fixed = np.array([True, True, False, False])
    result = single(unit, unit[None], mapping[0], fixed)
    check(result.elastic_gradient[0, 0], np.diag([.5, 1, 1]))
    check(result.elastic_strain[0, 0], np.diag([-.375, 0, 0]))
    check(result.energy, .5625 / 6)
    check(result.second_piola[0, 0], np.diag([-3, -.75, -.75]))
    check(result.first_piola[0, 0], -.75 * np.eye(3))
    forces = np.vstack((-np.ones(3), np.eye(3))) / 8
    check(result.nodal_force[0], forces)
    check(result.reaction[0], -forces * fixed[:, None])


def test_oblique_stretch(dtype):
    direction = np.array([[3, 4, 0], [0, 0, -2]], dtype)
    mapping = directional_prestrain(direction, np.array([1.5, .75], dtype))
    check(mapping[0], [[1.18, .24, 0], [.24, 1.32, 0], [0, 0, 1]])
    check(mapping[1], np.diag([1, 1, .75]))


def test_rotated_load(unit, dtype):
    mapping = np.array([[2, .5, 0], [0, 1, 0], [0, 0, 1]], dtype)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype)
    elastic = rotation @ np.diag(np.array([.5, 1, 1], dtype))
    current = unit @ mapping.T @ elastic.T + 2
    result = single(unit, current[None], mapping)
    check(result.elastic_gradient[0, 0], elastic)
    check(result.energy, .5625 / 6)
    stress = rotation @ np.array([[-.75, 0, 0], [.1875, -.75, 0], [0, 0, -.75]])
    check(result.first_piola[0, 0], stress)
    check(result.reaction[0], np.vstack((-stress.sum(axis=1), stress.T)) / 6)


def test_invalid_parameters(unit, dtype):
    with pytest.raises(ValueError, match='directions'):
        directional_prestrain(np.zeros((1, 3), dtype), np.ones(1, dtype))
    with pytest.raises(ValueError, match='stretches'):
        directional_prestrain(np.ones((1, 3), dtype), np.zeros(1, dtype))
    with pytest.raises(ValueError, match='prestrain'):
        single(unit, unit[None], np.eye(2, dtype=dtype))
    with pytest.raises(TypeError, match='prestrain'):
        single(unit, unit[None], np.eye(3, dtype=int))
    with pytest.raises(TypeError, match='boolean'):
        single(unit, unit[None], np.eye(3, dtype=dtype), 1)


def stored_energy(reference, current, mapping, bulk_lambda, shear):
    affine = np.column_stack((reference, np.ones(4)))
    affine[:, :3] = reference @ mapping.T
    coefficients = np.linalg.solve(affine, current)
    strain = (coefficients[:3] @ coefficients[:3].T - np.eye(3)) / 2
    volume = abs(np.linalg.det(reference[1:] - reference[0])) / 6
    return volume * (bulk_lambda * np.trace(strain)**2 / 2 + shear * np.sum(strain**2))


def test_shared_energy_derivatives(dtype):
    reference = np.array([[0, 0, 0], [1, 0, 0], [.25, 1, 0], [0, 0, 2], [0, .5, -1]], dtype)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
    maps = np.array([[[1, .25, 0], [0, 1.25, 0], [0, 0, 1]],
                     [[1, 0, 0], [.125, 1, .25], [0, 0, .875]]], dtype)
    current = reference + np.random.default_rng(32).uniform(-.1, .1, reference.shape).astype(dtype)
    lam, mu = np.array([[1, .5], [.75, 1.25]], dtype)
    fixed = np.array([[[True, False, True]]])
    result = fem_prestrain(reference, tets, current[None], maps, lam, mu, fixed)
    expected = np.zeros(reference.shape)
    for elem, nodes in enumerate(tets):
        original = reference[nodes].astype(float)
        points = current[nodes].astype(complex)
        material = maps[elem].astype(float), float(lam[elem]), float(mu[elem])
        check(result.energy[0, elem], stored_energy(original, points.real, *material))
        local = np.empty((4, 3))
        for index in np.ndindex(local.shape):
            perturbed = points.copy()
            perturbed[index] += 1e-20j
            local[index] = -stored_energy(original, perturbed, *material).imag / 1e-20
        check(result.element_force[0, elem], local)
        volume = abs(np.linalg.det(original[1:] - original[0])) / 6
        check(result.first_piola[0, elem], -local.T @ original / volume)
        expected[nodes] += local
    check(result.nodal_force[0], expected)
    check(result.reaction, np.where(fixed, -expected, 0))


@pytest.mark.parametrize('bad', [0, -1, np.nan, np.inf])
def test_invalid_map_isolated(unit, dtype, bad):
    maps = np.stack([np.eye(3, dtype=dtype)] * 2)
    maps[0, 1, 1] = bad
    maps[1, 0, 0] = 2
    material = np.array([np.nan, 2], dtype)
    with np.errstate(all='raise'):
        result = fem_prestrain(unit, np.tile(np.arange(4), (2, 1)), unit[None], maps, material, material, True)
    np.testing.assert_array_equal(result.valid, [False, True])
    for field in result[1:-2]:
        np.testing.assert_array_equal(field[:, 0], 0)
    forces = np.diag([.5625, .75, .75]) / 6
    expected = np.vstack((-forces.sum(axis=0), forces))
    check(result.nodal_force[0], expected)
    check(result.reaction[0], -expected)


@pytest.mark.parametrize('count', [7, 129])
def test_batch(unit, dtype, count):
    stretch = np.linspace(.75, 1.25, count, dtype=dtype)
    current = np.tile(unit, (count, 1, 1))
    current[:, 1, 0] = 2 * stretch
    fixed = np.arange(count)[:, None] % 2 == 0
    result = single(unit, current, np.diag(np.array([2, 1, 1], dtype)), fixed)
    axial = stretch.astype(float)
    strain = (axial**2 - 1) / 2
    check(result.energy[:, 0], 4 * strain**2 / 6)
    expected = np.zeros(current.shape)
    expected[:, 1, 0] = -4 * axial * strain / 6
    expected[:, 2, 1] = expected[:, 3, 2] = -2 * strain / 6
    expected[:, 0] = -expected.sum(axis=1)
    check(result.nodal_force, expected)
    check(result.reaction, np.where(fixed[..., None], -expected, 0))


CASES = [
    ('identity', 1), ('free', 1), ('restrained', 1), ('shear', 7), ('rotation', 7), ('shared', 7),
    ('singular', 7), ('reversed', 1), ('nan', 7), ('infinite', 7), ('collapsed', 1), ('shared', 129),
]


def _frame(case, count):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0.25, 1, 0], [0, 0.5, 1], [0.5, 0, -1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)
    mapping = np.array([[[1.125, 0.25, 0], [0, 1, -0.125], [0.125, 0, 1]],
                        [[1, 0, 0.125], [-0.125, 1.25, 0], [0, 0, 1]]], np.float32)
    current = np.broadcast_to(reference, (count, *reference.shape)).copy()
    fixed = np.arange(len(reference)) % 2 == 0
    if case in ('identity', 'free', 'restrained', 'collapsed'):
        tets, mapping = tets[:1], mapping[:1]
        if case == 'identity':
            mapping[0] = np.eye(3)
        elif case == 'free':
            mapping[0, 0, 0], mapping[0, 2, 0] = 1, 0
            current[:] = reference @ mapping[0].T
        elif case == 'restrained':
            mapping[0] = np.diag([1.25, 1, 1])
            fixed = True
        else:
            current.fill(0)
    else:
        amount = np.linspace(-0.125, 0.25, count, dtype=np.float32)
        current[:, 2, 0] += amount
        current[:, 4, 1] -= amount * 0.5
        if case == 'rotation':
            cosine, sine = np.cos(amount), np.sin(amount)
            rotation = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
            rotation[:, 0, 0] = rotation[:, 1, 1] = cosine
            rotation[:, 0, 1], rotation[:, 1, 0] = -sine, sine
            current = current @ rotation.swapaxes(1, 2)
        elif case == 'shared':
            fixed = (np.arange(current.size).reshape(current.shape) % 4) < 2
            current[-1, 3, 2] += 0.25
        elif case == 'shear':
            fixed = np.broadcast_to(fixed, current.shape[:2]).copy()
            fixed[::2] = ~fixed[::2]
        elif case == 'singular':
            mapping[1, 1] = mapping[1, 0]
        elif case == 'reversed':
            mapping[1, 0] *= -1
        elif case in ('nan', 'infinite'):
            mapping[1, 0, 1] = np.nan if case == 'nan' else -np.inf
    lame_lambda = np.array([1.5, 2.75], np.float32)[:len(tets)]
    lame_mu = np.array([0.625, 1.25], np.float32)[:len(tets)]
    return reference, tets, current, mapping, lame_lambda, lame_mu, fixed


def _check(case, actual, expected):
    from neuron_sim.fem.material.fem_prestrain import kernel as fem

    assert actual._fields == expected._fields == fem.BINDING.writes
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    peaks = {}
    for name in expected._fields[1:]:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all() and np.isfinite(target).all()
        if name not in ('nodal_force', 'reaction'):
            np.testing.assert_array_equal(value[:, ~expected.valid], 0)
        if name == 'reaction' or (case in ('free', 'identity') and name != 'elastic_gradient'):
            np.testing.assert_array_equal(value[target == 0], 0)
        reference = target.astype(np.float64)
        ratio = np.abs(value - reference) / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference)))
        peaks[name] = float(ratio.max())
        assert peaks[name] <= 1, (name, peaks[name], np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', CASES)
def test_nki(case, count):
    from neuron_sim.fem.material.fem_prestrain import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _frame(case, count)
    expected = numpy_ref(*inputs)
    with simulator_only():
        actual = fem.fem_prestrain(*inputs)
    _check(case, actual, expected)


@pytest.mark.simulator
def test_nki_rebind_prestrain():
    from neuron_sim.fem.material.fem_prestrain import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _frame('restrained', 1)
    program = fem.build(*inputs[:2])
    current, mapping, *material = inputs[2:]
    identity = np.eye(3, dtype=np.float32)[None]
    with simulator_only():
        unloaded = program.run(current, identity, *material)
        loaded = program.run(current, mapping, *material)
    _check('identity', unloaded, numpy_ref(*inputs[:3], identity, *material))
    _check('restrained', loaded, numpy_ref(*inputs))
    np.testing.assert_array_equal(unloaded.reaction, 0)
    assert loaded.energy.item() > 0 and np.any(loaded.reaction)
    np.testing.assert_array_equal(loaded.reaction, -loaded.nodal_force)


@pytest.mark.compiled
@pytest.mark.parametrize('case,count', CASES)
def test_trn2(case, count, tmp_path, monkeypatch):
    from neuron_sim.fem.material.fem_prestrain import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()
    inputs = _frame(case, count)
    expected = numpy_ref(*inputs)
    program = fem.build(*inputs[:2])
    assert 0 < program.sbuf_peak <= CAPACITY
    batches = []

    def launch(*args):
        folder = tmp_path / str(len(batches))
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        counts = compiler['instruction_counts'](folder)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        valid = outputs[0]
        assert valid.shape == (128, 1, len(expected.valid), 1) and valid.dtype == np.int32
        np.testing.assert_array_equal(valid[..., 0], np.broadcast_to(expected.valid, valid.shape[:-1]))
        assert all(output.dtype == np.float32 for output in outputs[1:])
        batches.append(neff)
        return outputs

    actual = program.run(*inputs[2:], launch=launch)
    assert len(batches) == (count + 127) // 128
    _check(case, actual, expected)
