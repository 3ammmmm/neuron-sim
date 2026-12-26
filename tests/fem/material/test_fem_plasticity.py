"""Independent axial and principal-stress checks for tetrahedral J2 plasticity, then independent reference
and NKI trajectories, including scheduled trn2 replay.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.material.fem_plasticity.reference import fem_plasticity
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), (actual, expected, ratio.max())


def unit(dtype, gradient, initial=3/32, slope=2):
    reference = np.eye(4, 3, -1, dtype=dtype)
    displacement = (reference @ np.asarray(gradient, dtype=dtype).T)[None]
    materials = [np.array([value], dtype=dtype) for value in (2, 3, initial, slope)]
    plastic = np.zeros((1, 1, 3, 3), dtype=dtype)
    return [reference, np.array([[0, 1, 2, 3]]), displacement, *materials, plastic, np.zeros((1, 1), dtype)]


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('slope', [0, 2])
def test_axial_history(dtype, sign, slope):
    """For Poisson ratio zero, E=6 and lateral strain is entirely plastic."""
    axis = np.diag([1., -0.5, -0.5])
    plastic = np.zeros((1, 1, 3, 3), dtype=dtype)
    accumulated = np.zeros((1, 1), dtype=dtype)
    previous = total = 0.
    for target in (0., 1/128, 3/64, None, 1/128, 5/64, -1/32):
        axial = previous if target is None else sign * target
        predictor = 6 * (axial - previous)
        limit = 3/32 + slope * total
        delta = max(abs(predictor) - limit, 0.) / (6 + slope)
        current = previous + np.sign(predictor) * delta
        axial_stress = 6 * (axial - current)
        strain = np.diag([axial, -current / 2, -current / 2])
        stress = np.diag([axial_stress, 0., 0.])
        trial = stress + 6 * (current - previous) * axis
        args = unit(dtype, strain, slope=slope)
        args[-2:] = plastic, accumulated
        result = fem_plasticity(*args)
        np.testing.assert_array_equal(plastic[0, 0], previous * axis)
        np.testing.assert_array_equal(accumulated, total)
        check(result.strain, strain)
        check(result.trial_stress, trial)
        check(result.trial_equivalent, abs(trial[0, 0] - trial[1, 1]))
        np.testing.assert_array_equal(result.yielded, delta > 0)
        check(result.plastic_increment, delta)
        check(result.stress, stress)
        check(result.plastic_strain, current * axis)
        check(result.equivalent_plastic_strain, total + delta)
        check(result.nodal_force, [[axial_stress / 6, 0, 0], [-axial_stress / 6, 0, 0], [0]*3, [0]*3])
        if not delta:
            np.testing.assert_array_equal(result.plastic_strain, plastic)
            np.testing.assert_array_equal(result.equivalent_plastic_strain, accumulated)
        if target is None:
            assert np.any(strain)
            np.testing.assert_array_equal(result.nodal_force, 0)
        previous, total = current, total + delta
        plastic, accumulated = result.plastic_strain, result.equivalent_plastic_strain


def test_reload_below_hardened_limit(dtype):
    loaded = fem_plasticity(*unit(dtype, np.diag([3/64, -3/256, -3/256])))
    release = unit(dtype, np.diag([3/128, -3/256, -3/256]))
    release[-2:] = loaded.plastic_strain, loaded.equivalent_plastic_strain
    unloaded = fem_plasticity(*release)
    np.testing.assert_array_equal(unloaded.stress, 0)
    args = unit(dtype, np.diag([11/256, -3/256, -3/256]))
    args[-2:] = unloaded.plastic_strain, unloaded.equivalent_plastic_strain
    result = fem_plasticity(*args)
    check(result.trial_equivalent, 30/256)
    assert 3/32 < result.trial_equivalent.item() < 9/64
    np.testing.assert_array_equal(result.yielded, False)
    np.testing.assert_array_equal(result.stress, result.trial_stress)
    np.testing.assert_array_equal(result.equivalent_plastic_strain, 3/128)


@pytest.mark.parametrize('dilation', [-1/16, 0, 1/16])
def test_hydrostatic_and_spin(dtype, dilation):
    gradient = dilation * np.eye(3) + np.array([[0, .03, 0], [-.03, 0, .02], [0, -.02, 0]])
    args = unit(dtype, gradient, initial=1/128)
    args[2] += dtype(0.125)
    result = fem_plasticity(*args)
    check(result.strain, dilation * np.eye(3))
    check(result.stress, 6 * dilation * np.eye(3))
    np.testing.assert_array_equal(result.yielded, False)
    np.testing.assert_array_equal(result.plastic_strain, 0)


def principal_solution(vertices, offsets, material, plastic, history):
    affine = np.column_stack((np.ones(4), vertices))
    basis = np.linalg.inv(affine)[1:]
    derivative = basis @ offsets
    strain = (derivative + derivative.T) / 2
    bulk, shear, initial, slope = material
    elastic = strain - plastic
    trial = 2 * shear * elastic + (bulk - 2 * shear / 3) * elastic.trace() * np.eye(3)
    principal, axes = np.linalg.eigh(trial)
    equivalent = np.linalg.norm(principal - np.roll(principal, 1)) / np.sqrt(2)
    limit = initial + slope * history
    assert abs(equivalent - limit) >= 16 * np.finfo(np.float32).eps * (1 + limit)
    stress = trial.copy()
    if equivalent > limit:
        radius = (slope * equivalent + 3 * shear * limit) / (slope + 3 * shear)
        returned = principal.mean() + (principal - principal.mean()) * radius / equivalent
        stress = (axes * returned) @ axes.T
    change = (trial - stress) / (2 * shear)
    increment = np.linalg.norm(change) * np.sqrt(2 / 3)
    local = -abs(np.linalg.det(affine)) / 6 * basis.T @ stress
    yielded = equivalent > limit
    return strain, trial, equivalent, yielded, increment, stress, plastic + change, history + increment, local


@pytest.mark.parametrize('count', [1, 7, 129])
def test_tensor_assembly(dtype, count):
    rng = np.random.default_rng(1807)
    reference = np.array([[1, 0, 0], [2, .25, 0], [1, 1, .5], [.5, 0, 1], [1, 0, -2], [2, 3, 4]], dtype)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
    displacement = rng.normal(0, .025, (count, 6, 3)).astype(dtype)
    materials = np.array([[3, 5], [2, 3], [.08, .4], [1, 4]], dtype)
    plastic = np.zeros((count, 2, 3, 3), dtype)
    plastic[..., 0, 2] = plastic[..., 2, 0] = rng.uniform(-.01, .01, (count, 2))
    history = rng.uniform(.02, .06, (count, 2)).astype(dtype)
    valid = rng.random((count, 2)) > .2
    valid[-1] = True
    args = reference, tets, displacement, *materials, plastic, history, valid
    result = fem_plasticity(*args)
    expected = [np.zeros((count, 2, 3, 3)) for _ in range(2)]
    expected.extend([np.zeros((count, 2)), np.zeros_like(valid), np.zeros((count, 2)),
                     np.zeros_like(expected[0]), plastic.astype(float), history.astype(float),
                     np.zeros((count, 2, 4, 3)), np.zeros((count, 6, 3))])
    for env, elem in zip(*np.nonzero(valid), strict=True):
        nodes = tets[elem]
        solution = principal_solution(reference[nodes].astype(float), displacement[env, nodes].astype(float),
                                      materials[:, elem].astype(float), plastic[env, elem].astype(float),
                                      float(history[env, elem]))
        for field, value in zip(expected[:-1], solution, strict=True):
            field[env, elem] = value
        expected[-1][env, nodes] += solution[-1]
    for actual, target in zip(result, expected, strict=True):
        assert actual.shape == target.shape
        if target.dtype == bool:
            assert actual.dtype == bool
            np.testing.assert_array_equal(actual, target)
        else:
            assert actual.dtype == dtype
            check(actual, target)
    np.testing.assert_array_equal(result.nodal_force[:, -1], 0)


def test_reference_masked_history(dtype):
    args = unit(dtype, np.eye(3))
    args[-1].fill(.125)
    args[2].fill(np.inf)
    args[3].fill(np.nan)
    args[-2][0, 0] = np.diag([.125, -.0625, -.0625])
    with np.errstate(all='raise'):
        result = fem_plasticity(*args, valid=False)
    for field in (*result[:6], *result[-2:]):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.plastic_strain, args[-2])
    np.testing.assert_array_equal(result.equivalent_plastic_strain, args[-1])


def test_invalid_reference(dtype):
    args = unit(dtype, np.eye(3))
    args[0][3] = args[0][0]
    with pytest.raises(ValueError, match='volume'):
        fem_plasticity(*args, valid=False)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.25, -.5, -1], [2, 2, 2]], np.float32)
TETS = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
MATERIAL = np.array([[2, 3], [3, 2], [.45, .3], [1.5, 0]], np.float32)
TOL = 16 * np.finfo(np.float32).eps


def _compiled(program, folder):
    from nki import _config

    compiler = compiled.namespace()
    work = folder / 'sg00'
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def launch(*args):
        if not work.exists():
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= 212984
        else:
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            for name, array in zip(program.reads, args, strict=True):
                np.save(work / f'{name}.npy', array)
            for output in outputs:
                output.unlink()
            subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}',
                            f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
            result = tuple(np.load(output) for output in outputs)
        assert result[3].dtype == np.int32 and np.isin(result[3], [0, 1]).all()
        return result

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def program(request, tmp_path_factory):
    from neuron_sim.fem.material.fem_plasticity import kernel

    leaf = kernel.build(REFERENCE, TETS)
    if request.param == 'compiler':
        with patch.object(leaf, 'simulate_batch', _compiled(leaf, tmp_path_factory.mktemp('plasticity'))):
            yield leaf
    else:
        yield leaf


def _trajectory(program, count):
    shape = (count, len(TETS))
    initial = np.zeros((*shape, 3, 3), np.float32)
    initial[2::5, :, 0, 1] = initial[2::5, :, 1, 0] = .008
    old = initial, np.full(shape, .02, np.float32)
    expected_old = tuple(field.copy() for field in old)
    modes = np.array([np.diag([1, 0, 0]), [[0, 1, 0], [0, 0, 0], [0, 0, 0]], np.eye(3),
                      np.diag([-.7, .35, .35]), [[0, 0, .5], [0, 0, -.5], [.5, -.5, 0]]], np.float32)
    direction = REFERENCE @ modes[np.arange(count) % len(modes)].swapaxes(1, 2)
    direction *= np.linspace(1, 1.15, count, dtype=np.float32)[:, None, None]
    for step, load in enumerate((.015, .16, .12, .235)):
        valid = np.ones(shape, bool)
        valid[3::7, 1] = False
        valid[5::11] = False
        if step == 2:
            valid[1::4, 0] = False
        displacement = direction * load + np.array([.01, -.02, .03], np.float32)
        displacement[~valid[:, 1], 4] = np.nan
        inputs = displacement, *MATERIAL
        before = tuple(field.copy() for field in old)
        actual = program.run(*inputs, *old, valid)
        expected = fem_plasticity(REFERENCE, TETS, *inputs, *expected_old, valid)
        for original, field in zip(before, old, strict=True):
            np.testing.assert_array_equal(original, field)
        yield actual, expected, valid, old, expected_old
        old = actual.plastic_strain, actual.equivalent_plastic_strain
        expected_old = expected.plastic_strain, expected.equivalent_plastic_strain


@pytest.fixture(scope='module', params=[1, 7, 128, 129])
def frames(program, request):
    return list(_trajectory(program, request.param))


def _compare(actual, expected, valid, old, expected_old, material=MATERIAL):
    limit = material[2] + material[3] * expected_old[1]
    near = valid & (abs(expected.trial_equivalent - limit) < TOL * (abs(limit) + 1))
    assert near.sum() <= .01 * near.size
    np.testing.assert_array_equal(actual.yielded, expected.yielded, strict=True)
    for field, previous in zip((actual.plastic_strain, actual.equivalent_plastic_strain), old, strict=True):
        np.testing.assert_array_equal(field[~actual.yielded], previous[~actual.yielded])
    for name in expected._fields:
        if name == 'yielded':
            continue
        result, target = getattr(actual, name), getattr(expected, name)
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        if name == 'nodal_force':
            np.testing.assert_array_equal(result[:, -1], 0)
            np.testing.assert_array_equal(result[~valid.any(axis=1)], 0)
        elif name not in ('plastic_strain', 'equivalent_plastic_strain'):
            np.testing.assert_array_equal(result[~valid], 0)
        ratio = abs(result.astype(float) - target) / (TOL * (abs(target.astype(float)) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], target[worst])


@pytest.mark.parametrize('step', range(4), ids=['elastic', 'plastic', 'unload', 'reload'])
def test_loading(frames, step):
    _compare(*frames[step])
    actual = frames[step][0]
    assert actual.yielded[0, 0] == (step in (1, 3))
    assert np.any(actual.nodal_force[0, 0] != actual.element_force[0, 0, 0])


def test_random_assembly(program):
    rng = np.random.default_rng(118)
    count = 2049
    displacement = rng.normal(0, .035, (count, 6, 3)).astype(np.float32)
    material = np.array([[3, 5], [2, 3], [.08, .4], [1, 4]], np.float32)
    plastic = np.zeros((count, 2, 3, 3), np.float32)
    plastic[..., 0, 2] = plastic[..., 2, 0] = rng.uniform(-.01, .01, (count, 2))
    history = rng.uniform(.02, .06, (count, 2)).astype(np.float32)
    valid = rng.random((count, 2)) > .2
    valid[-1] = True
    args = displacement, *material, plastic, history, valid
    expected = fem_plasticity(REFERENCE, TETS, *args)
    actual = program.run(*args)
    _compare(actual, expected, valid, (plastic, history), (plastic, history), material)


def test_kernel_masked_history(program):
    plastic = np.zeros((7, 2, 3, 3), np.float32)
    plastic[:, 1] = np.nan
    history = np.zeros((7, 2), np.float32)
    history[:, 1] = np.inf
    material = MATERIAL.copy()
    material[:, 1] = np.nan
    displacement = np.zeros((7, 6, 3), np.float32)
    displacement[:, 4] = np.nan
    displacement[-1] = np.inf
    valid = np.tile([True, False], (7, 1))
    valid[-1] = False
    with np.errstate(all='raise'):
        result = program.run(displacement, *material, plastic, history, valid)
    np.testing.assert_array_equal(result.plastic_strain, plastic)
    np.testing.assert_array_equal(result.equivalent_plastic_strain, history)
    for field in (*result[:6], *result[8:]):
        np.testing.assert_array_equal(field, 0)
