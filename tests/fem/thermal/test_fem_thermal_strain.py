"""Closed forms and an independent element-matrix thermoelastic reference.

Run thermal strain frames through NKI and one scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_thermal_strain.reference import fem_thermal_strain
from neuron_sim.fem.thermal.fem_thermal_strain.reference import fem_thermal_strain as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _unit(dtype, stretch, temperatures, alpha, fixed):
    reference = np.vstack((np.zeros(3), np.eye(3))).astype(dtype)
    current = reference[None] * np.asarray(stretch, dtype=dtype)
    return fem_thermal_strain(
        reference, np.arange(4)[None], current, np.array([temperatures], dtype),
        np.array([20], dtype), np.array([alpha], dtype), np.array([2], dtype), np.array([3], dtype), fixed,
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('stretch', [0.75, 1.25])
def test_reference_free_expansion(dtype, stretch):
    strain = (stretch**2 - 1) / 2
    temperature = 20 + 32 * strain
    result = _unit(dtype, stretch, [temperature] * 4, 1 / 32, False)
    np.testing.assert_array_equal(result.element_temperature, [[temperature]])
    np.testing.assert_array_equal(result.thermal_strain[0, 0], strain * np.eye(3))
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_fully_fixed(dtype, sign):
    result = _unit(dtype, 1, [20] * 3 + [20 + sign * 64], 1 / 32, True)
    np.testing.assert_array_equal(result.element_temperature, [[20 + sign * 16]])
    np.testing.assert_array_equal(result.elastic_strain[0, 0], -sign * 0.5 * np.eye(3))
    np.testing.assert_array_equal(result.second_piola[0, 0], -sign * 6 * np.eye(3))
    expected = sign * np.vstack((-np.ones(3), np.eye(3)))
    np.testing.assert_array_equal(result.element_force[0, 0], expected)
    np.testing.assert_array_equal(result.nodal_force[0], expected)
    np.testing.assert_array_equal(result.reaction[0], -expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('alpha, temperatures', [(0, [2, 7, 31, 80]), (0.25, [10, 20, 22, 28])])
def test_mechanical_only(dtype, alpha, temperatures):
    result = _unit(dtype, [2, 1, 1], temperatures, alpha, [True, False, False, False])
    np.testing.assert_array_equal(result.thermal_strain, 0)
    np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([12, 3, 3]))
    np.testing.assert_array_equal(result.first_piola[0, 0], np.diag([24, 3, 3]))
    np.testing.assert_array_equal(result.nodal_force[0], [[4, 0.5, 0.5], [-4, 0, 0], [0, -0.5, 0], [0, 0, -0.5]])
    np.testing.assert_array_equal(result.reaction[0, 0], [-4, -0.5, -0.5])
    np.testing.assert_array_equal(result.reaction[0, 1:], 0)


def _element_matrix(vertices, positions, temperatures, baseline, alpha, bulk_lambda, shear):
    basis = np.column_stack((np.ones(4), vertices))
    coefficients = np.linalg.solve(basis, np.eye(4))
    weights = np.r_[1, vertices.mean(axis=0)] @ coefficients
    centroid = temperatures @ weights
    derivative = np.kron(coefficients[1:], np.eye(3))
    mapped = (derivative @ positions.reshape(len(positions), 12).T).T.reshape(-1, 3, 3)
    identity = np.eye(3)
    thermal = (alpha * (centroid - baseline))[:, None, None] * identity
    elastic = (mapped @ mapped.transpose(0, 2, 1) - identity) / 2 - thermal
    constitutive = 2 * shear * np.eye(9) + bulk_lambda * np.outer(identity, identity)
    stress = (elastic.reshape(-1, 9) @ constitutive).reshape(-1, 3, 3)
    piola_transpose = stress @ mapped
    volume = abs(np.linalg.det(basis)) / 6
    force = -volume * (piola_transpose.reshape(-1, 9) @ derivative)
    return centroid, thermal, elastic, stress, piola_transpose.transpose(0, 2, 1), force.reshape(-1, 4, 3)


def _reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert ratio.max() <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_element_matrix_and_assembly(dtype, nenv):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0.25, 1, 0], [0, 0.5, 2], [0.5, 0, -1], [3, 2, 1]], dtype)
    tets = np.array([[2, 0, 1, 3], [4, 1, 0, 2]])
    rng = np.random.default_rng(16016)
    current = (reference + rng.uniform(-0.125, 0.125, (nenv, *reference.shape))).astype(dtype)
    temperature = rng.uniform(5, 45, (nenv, len(reference))).astype(dtype)
    parameters = np.array([[15, 32], [0.015, 0.004], [0.5, 1.25], [1, 0.75]], dtype)
    fixed = (np.arange(nenv)[:, None] + np.arange(len(reference))) % 3 == 0
    result = fem_thermal_strain(reference, tets, current, temperature, *parameters, fixed)
    nodal = np.zeros_like(current, dtype=np.float64)
    magnitude = np.zeros_like(nodal)
    for element, nodes in enumerate(tets):
        expected = _element_matrix(
            reference[nodes].astype(np.float64), current[:, nodes].astype(np.float64),
            temperature[:, nodes].astype(np.float64), *parameters[:, element].astype(np.float64),
        )
        for field, target in zip(result[:6], expected, strict=True):
            _reference_check(field[:, element], target, dtype)
        nodal[:, nodes] += expected[-1]
        magnitude[:, nodes] += np.abs(expected[-1])
    _reference_check(result.nodal_force, nodal, dtype, magnitude)
    _reference_check(result.reaction, np.where(fixed[..., None], -nodal, 0), dtype, magnitude)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.nodal_force[:, -1], 0)


REST = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.25, .5, -2], [4, 3, 6]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def program(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.fem.thermal.fem_thermal_strain import kernel
    from neuron_sim.runtime.conv import CAPACITY

    leaf = kernel.build(REST, TETS)
    if request.param == 'level1':
        return leaf
    folder = tmp_path_factory.mktemp('thermal')
    compile_trn2 = compiled.namespace()['compile_trn2']
    ports = tuple(np.ones(shape, dtype) for shape, dtype in zip(leaf.shapes, leaf.dtypes, strict=True))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compile_trn2(leaf.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= CAPACITY
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(8)]

    def replay(*args):
        for name, port in zip(leaf.reads, args, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in paths:
            path.unlink()
        launch = subprocess.run(
            [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
             '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
            cwd=work, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        assert launch.stdout.count('bir_sim_0 finished') == 1, launch.stdout
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(*ports), outputs, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    leaf.simulate_batch = replay
    return leaf


def _kernel_check(program, current, temperature, material, fixed, valid=True):
    actual = program.run(current, temperature, *material, fixed, valid)
    valid = np.broadcast_to(valid, (len(current), len(TETS)))
    fixed = np.broadcast_to(fixed, temperature.shape)
    expected = numpy_ref(REST, TETS, current, temperature, *material, fixed)
    if not valid.all():
        for value in expected[:6]:
            value[~valid] = 0
        expected.nodal_force.fill(0)
        np.add.at(expected.nodal_force, (slice(None), TETS), expected.element_force)
        expected.reaction[:] = np.where(fixed[..., None], -expected.nodal_force, 0)
    magnitude = np.zeros(current.shape, np.float64)
    np.add.at(magnitude, (slice(None), TETS), np.abs(expected.element_force))
    assert actual._fields == expected._fields == program.writes
    worst = (0., '', 0, 0.)
    for index, (name, got, target) in enumerate(zip(program.writes, actual, expected, strict=True)):
        assert got.dtype == target.dtype == np.float32 and got.shape == target.shape
        scale = np.abs(target.astype(np.float64)) if index < 6 else magnitude
        error = np.abs(got.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(location[0]), float(error.max())))
        if index < 6:
            np.testing.assert_array_equal(got[~valid], 0)
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.nodal_force[fixed])
    np.testing.assert_array_equal(actual.nodal_force[:, -1], 0)
    return actual


@pytest.mark.parametrize('stretch', [.75, 1.25])
def test_kernel_free_expansion(program, stretch):
    strain = (stretch**2 - 1) / 2
    temperatures = np.full((1, len(REST)), 20 + 32 * strain, np.float32)
    material = np.tile(np.array([20, 1 / 32, 2, 3], np.float32)[:, None], (1, 2))
    result = _kernel_check(program, REST[None] * stretch, temperatures, material, False)
    np.testing.assert_array_equal(result.thermal_strain[0, 0], strain * np.eye(3))
    for value in result[2:]:
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_fixed_corner(program, sign):
    temperatures = np.full((1, len(REST)), 20, np.float32)
    temperatures[0, 3] += sign * 64
    material = np.tile(np.array([20, 1 / 32, 2, 3], np.float32)[:, None], (1, 2))
    result = _kernel_check(program, REST[None], temperatures, material, True)
    expected = sign * np.vstack((-np.ones(3), np.eye(3)))
    np.testing.assert_array_equal(result.element_temperature, [[20 + sign * 16, 20]])
    np.testing.assert_array_equal(result.nodal_force[0, :4], expected)
    np.testing.assert_array_equal(result.reaction[0, :4], -expected)


def _frame(nenv):
    rng = np.random.default_rng(116)
    current = (REST + rng.uniform(-.125, .125, (nenv, *REST.shape))).astype(np.float32)
    temperatures = rng.uniform(5, 45, (nenv, len(REST))).astype(np.float32)
    material = np.array([[15, 32], [.015, .004], [.5, 1.25], [1, .75]], np.float32)
    fixed = (np.arange(nenv)[:, None] + np.arange(len(REST))) % 3 == 0
    return current, temperatures, material, fixed


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rebind(program, nenv):
    current, temperatures, material, fixed = _frame(nenv)
    initial = _kernel_check(program, current, temperatures, material, fixed)
    changed = temperatures.copy()
    changed[-1, 3] += 16
    heated = _kernel_check(program, current, changed, material, fixed)
    np.testing.assert_array_equal(heated.nodal_force[:-1], initial.nodal_force[:-1])
    np.testing.assert_array_equal(heated.element_force[:, 1], initial.element_force[:, 1])
    assert np.any(heated.nodal_force[-1, :3] != initial.nodal_force[-1, :3])
    other = np.array([[21, 19], [.003, .01], [1, .75], [.5, .25]], np.float32)
    adjusted = _kernel_check(program, current, changed, other, fixed)
    assert np.any(adjusted.first_piola != heated.first_piola)
    released = _kernel_check(program, current, changed, other, ~fixed)
    np.testing.assert_array_equal(released.nodal_force, adjusted.nodal_force)
    assert np.any(released.reaction != adjusted.reaction)
    restored = _kernel_check(program, current, temperatures, material, fixed)
    for before, after in zip(initial, restored, strict=True):
        np.testing.assert_array_equal(before, after)


def test_invalid_shared(program):
    current, temperatures, material, fixed = _frame(7)
    valid = (np.arange(7)[:, None] & np.array([1, 2])) != 0
    current[~valid[:, 1], 4] = np.nan
    temperatures[~valid[:, 0], 3] = np.nan
    result = _kernel_check(program, current, temperatures, material, fixed, valid)
    np.testing.assert_array_equal(result.nodal_force[~valid.any(axis=1)], 0)


@pytest.mark.simulator
def test_invalid_reference():
    from neuron_sim.fem.thermal.fem_thermal_strain import kernel

    with pytest.raises(ValueError, match='reference volume'):
        kernel.build(REST, np.array([[0, 1, 2, 2]]))


@pytest.mark.simulator
def test_empty_mesh():
    from neuron_sim.fem.thermal.fem_thermal_strain import kernel

    current, temperatures, material, fixed = _frame(7)
    args = REST, TETS[:0], current, temperatures, *material[:, :0], fixed
    for got, expected in zip(kernel.fem_thermal_strain(*args), numpy_ref(*args), strict=True):
        np.testing.assert_array_equal(got, expected, strict=True)
