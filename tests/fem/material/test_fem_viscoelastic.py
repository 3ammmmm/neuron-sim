"""Analytic relaxation and independent affine tetrahedron assembly, then two-level checks of material state,
stress and shared-node assembly.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_viscoelastic.reference import fem_viscoelastic
from neuron_sim.fem.material.fem_viscoelastic.reference import fem_viscoelastic as numpy_ref
from tests.support import compiled as compiled_support

UNIT = np.vstack((np.zeros(3), np.eye(3)))
TET = np.array([[0, 1, 2, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1, ratio


def _unit(dtype, stretch, history, dt, **options):
    reference = UNIT.astype(dtype)
    current = reference[None] * np.array([stretch, 1, 1], dtype)
    material = np.array([[1], [2], [3], [1], [0.5]], dtype)
    return fem_viscoelastic(reference, TET, current, history, *material, dt, **options)


def test_step_and_hold(dtype):
    history = np.zeros((1, 1, 3, 3), dtype)
    elapsed = 0
    for dt in (0, 0.125, 0.25, 0.625, 1, 50):
        result = _unit(dtype, 1.5, history, dt)
        elapsed += dt
        decay = np.exp(-elapsed / 0.5)
        strain = np.diag([0.625, 0, 0])[None, None]
        equilibrium = 0.625 * np.diag([5, 1, 1])[None, None]
        transient = 0.625 * decay * np.diag([5, 3, 3])[None, None]
        _reference_check(result.strain, strain)
        _reference_check(result.history, strain * (1 - decay))
        _reference_check(result.equilibrium, equilibrium)
        _reference_check(result.transient, transient)
        _reference_check(result.second_piola, equilibrium + transient)
        _reference_check(result.nodal_force[0, 1], [-1.5 * 0.625 * 5 * (1 + decay) / 6, 0, 0])
        history = result.history


def test_unload(dtype):
    loaded = _unit(dtype, 1.5, np.zeros((1, 1, 3, 3), dtype), 0.5)
    history = loaded.history
    for step in range(1, 5):
        result = _unit(dtype, 1, history, 0.25)
        remaining = 0.625 * (1 - np.exp(-1)) * np.exp(-step / 2)
        _reference_check(result.history, np.diag([remaining, 0, 0])[None, None])
        _reference_check(result.second_piola, -remaining * np.diag([5, 3, 3])[None, None])
        np.testing.assert_array_equal(result.equilibrium, 0)
        assert result.nodal_force[0, 1, 0] > 0
        history = result.history


def test_rigid_motion(dtype):
    reference = UNIT.astype(dtype)
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype)
    current = reference[None] @ rotation.T + 3
    result = fem_viscoelastic(reference, TET, current, np.zeros((1, 1, 3, 3), dtype), *np.ones((5, 1), dtype), 1)
    assert result.active.all()
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def _assemble(reference, tets, current, history, material, dt):
    volume = np.empty(len(tets))
    tensors = np.empty((6, *history.shape))
    strain, updated, equilibrium, transient, second, first = tensors
    local = np.empty((*history.shape[:2], 4, 3))
    nodal = np.zeros(current.shape)
    for elem, nodes in enumerate(tets):
        basis = np.column_stack((reference[nodes], np.ones(4)))
        volume[elem] = abs(np.linalg.det(basis)) / 6
        gradients = np.linalg.solve(basis, np.eye(4))[:3]
        lam, mu, branch_lam, branch_mu, tau = material[:, elem].astype(float)
        decay = np.exp(-dt / tau)
        for env, positions in enumerate(current):
            index = env, elem
            mapping = np.linalg.solve(basis, positions[nodes])[:3].T
            green = (mapping.T @ mapping - np.eye(3)) / 2
            strain[index] = green
            updated[index] = green + decay * (history[index] - green)
            elastic = green - updated[index]
            equilibrium[index] = lam * np.trace(green) * np.eye(3) + 2 * mu * green
            transient[index] = branch_lam * np.trace(elastic) * np.eye(3) + 2 * branch_mu * elastic
            second[index] = equilibrium[index] + transient[index]
            first[index] = mapping @ second[index]
            for corner, node in enumerate(nodes):
                force = -volume[elem] * first[index] @ gradients[:, corner]
                local[env, elem, corner] = force
                nodal[env, node] += force
    return volume, *tensors, local, nodal


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes_and_reset(dtype, count):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0.5, 1, 0], [0, 0, 1], [0, 0.25, -2], [5, 5, 5]], dtype)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
    material = np.array([[0.5, 1], [1, 0.25], [1, 0.5], [0.5, 1], [0.125, 2]], dtype)
    history = np.zeros((count, 2, 3, 3), dtype)
    expected_history = history.astype(float)
    rng = np.random.default_rng(14014)
    for step, dt in enumerate((0.125, 0.5, 0.25)):
        current = (reference + rng.uniform(-0.08, 0.08, (count, *reference.shape))).astype(dtype)
        reset = (np.arange(count) % 3 == 2) & (step == 1)
        expected_history[reset] = 0
        expected = _assemble(reference, tets, current, expected_history, material, dt)
        before = history.copy()
        result = fem_viscoelastic(reference, tets, current, history, *material, dt, reset=reset)
        np.testing.assert_array_equal(history, before)
        np.testing.assert_array_equal(result.active, np.ones((count, 2), bool))
        np.testing.assert_array_equal(result.nodal_force[:, -1], 0)
        for actual, target in zip((result.volume, *result[2:]), expected, strict=True):
            assert actual.dtype == dtype
            _reference_check(actual, target)
        history = result.history
        expected_history = expected[2]


def test_failed_elements(dtype):
    reference = np.vstack((UNIT, [0, 0, -1])).astype(dtype)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    current = np.tile(reference, (5, 1, 1))
    current[:, 4, 2] = -1.5
    current[:, 3, 2] = [0, -1, np.nan, np.inf, 1.5]
    history = np.full((5, 2, 3, 3), 0.125, dtype)
    valid = np.ones((5, 2), bool)
    valid[-1, 0] = False
    reset = np.array([False, False, True, False, False])
    with np.errstate(all='raise'):
        result = fem_viscoelastic(reference, tets, current, history, *np.ones((5, 2), dtype), 1, valid, reset)
    np.testing.assert_array_equal(result.active, [[False, True]] * 5)
    np.testing.assert_array_equal(result.history[~reset, 0], history[~reset, 0])
    np.testing.assert_array_equal(result.history[reset, 0], 0)
    for field in (result.strain, *result[4:9]):
        np.testing.assert_array_equal(field[:, 0], 0)
    np.testing.assert_array_equal(result.nodal_force[:, 3], 0)
    np.testing.assert_array_equal(result.nodal_force[:, tets[1]], result.element_force[:, 1])
    assert np.all(result.nodal_force[:, 4, 2] > 0)


@pytest.mark.parametrize('dt', [-1, np.inf, np.nan])
def test_bad_step(dtype, dt):
    with pytest.raises(ValueError, match='dt'):
        _unit(dtype, 1, np.zeros((1, 1, 3, 3), dtype), dt)


@pytest.mark.parametrize(('index', 'value'), [(0, -1), (1, np.nan), (2, np.inf), (3, -1), (4, 0), (4, -1)])
def test_bad_material(dtype, index, value):
    reference = UNIT.astype(dtype)
    material = np.ones((5, 1), dtype)
    material[index] = value
    with pytest.raises(ValueError, match='moduli'):
        fem_viscoelastic(reference, TET, reference[None], np.zeros((1, 1, 3, 3), dtype), *material, 1)


def test_degenerate_reference_even_when_masked(dtype):
    reference = UNIT.astype(dtype)
    reference[3] = reference[2]
    history = np.zeros((1, 1, 3, 3), dtype)
    with pytest.raises(ValueError, match='reference volume'):
        fem_viscoelastic(reference, TET, reference[None], history, *np.ones((5, 1), dtype), 1, False)


REST = np.array([[0, 0, 0], [2, 0, 0], [.5, 1, 0], [0, 0, 1], [0, .25, -2], [5, 5, 5]], np.float32)
TETS = np.array([[0, 1, 2, 3], [1, 2, 0, 4]], np.int32)
MATERIAL = np.array([[.5, 1], [1, .25], [1, .5], [.5, 1], [.125, 2]], np.float32)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, monkeypatch, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(program, *args):
            with simulator_only():
                return program.run(*args)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.namespace()['compile_trn2']
    batches = count()

    def compiled(program, *args):
        def launch(*inputs):
            folder = tmp_path / f'batch-{next(batches)}'
            folder.mkdir()
            neff, outputs = compiler(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert outputs[0].dtype == np.int32
            assert np.isin(outputs[0], [0, 1]).all()
            return outputs

        return program.run(*args, launch=launch)

    return compiled


def _kernel_check(actual, expected, tets, step):
    np.testing.assert_array_equal(actual.active, expected.active, strict=True)
    for name in expected._fields:
        if name == 'active':
            continue
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(target))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = np.abs(target.astype(np.float64))
        rounds = 1
        if name == 'nodal_force':
            scale.fill(0)
            np.add.at(scale, (slice(None), tets), np.abs(expected.element_force))
            rounds = step
        elif name != 'volume':
            np.testing.assert_array_equal(value[~expected.active], target[~expected.active])
        error = np.abs(value[finite].astype(np.float64) - target[finite])
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + scale[finite])
        ratio = (error / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio)


@pytest.mark.simulator
@pytest.mark.parametrize('case', [
    'instant', 'hold', 'unload', 'rotate', 'shared', 'partial_reset', 'inactive_reset', 'frozen',
    'inverted', 'nan_node', 'inf_node', 'tiny_dt', 'long_dt', 'branch_only', 'reordered', 'tail129',
])
def test_frame(advance, case):
    from neuron_sim.fem.material.fem_viscoelastic import kernel

    count = 129 if case == 'tail129' else (1 if case in ('instant', 'hold', 'unload', 'rotate') else 7)
    tets = TETS[::-1] if case == 'reordered' else TETS
    program = kernel.build(REST, tets)
    rng = np.random.default_rng(114)
    current = (REST + rng.uniform(-.08, .08, (count, *REST.shape))).astype(np.float32)
    material = MATERIAL.copy()
    history = rng.uniform(-.1, .1, (count, 2, 3, 3)).astype(np.float32)
    history += history.swapaxes(-1, -2)
    reset = np.zeros(count, bool)
    valid = np.ones((count, 2), bool)
    intervals = [.25]
    if case in ('instant', 'hold', 'unload'):
        history.fill(0)
        current[:] = REST * [1.5, 1, 1]
        intervals = {'instant': [0], 'hold': [.125, .25, .5], 'unload': [.5, .25, .125]}[case]
    elif case == 'rotate':
        history.fill(0)
        current[:] = REST @ np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]) + 3
    elif case in ('partial_reset', 'inactive_reset', 'tail129'):
        reset[1::3] = True
        if case == 'inactive_reset':
            valid[1::2, 0] = False
            history[reset] = np.nan
        if case == 'partial_reset':
            intervals = [.125, .375]
    elif case == 'frozen':
        valid[::2, 1] = False
        history[~valid] = np.nan
    elif case == 'inverted':
        current[::2, 3, 2] = -1
    elif case == 'nan_node':
        current[::2, 3, 0] = np.nan
    elif case == 'inf_node':
        current[1::2, 4, 2] = -np.inf
    elif case == 'tiny_dt':
        intervals = [1e-5]
    elif case == 'long_dt':
        intervals = [12.]
    elif case == 'branch_only':
        material[:2] = 0
    reference_history = history.copy()
    for step, dt in enumerate(intervals, 1):
        if case == 'unload' and step > 1:
            current[:] = REST
        clear = reset if case != 'partial_reset' or step == 2 else False
        before = history.copy()
        expected = numpy_ref(REST, tets, current, reference_history, *material, dt, valid, clear)
        actual = advance(program, current, history, *material, dt, valid, clear)
        np.testing.assert_array_equal(history, before)
        _kernel_check(actual, expected, tets, step)
        np.testing.assert_array_equal(actual.nodal_force[:, 5], 0)
        if case == 'rotate':
            for field in actual[2:]:
                np.testing.assert_array_equal(field, 0)
        if case == 'instant':
            np.testing.assert_array_equal(actual.strain[..., 0, 0], .625)
            np.testing.assert_array_equal(actual.history, 0)
        if case == 'unload' and step > 1:
            assert (actual.transient[..., 0, 0] < 0).all()
        if case == 'tail129':
            assert not np.array_equal(actual.history[0], actual.history[128])
        history, reference_history = actual.history, expected.history


@pytest.mark.simulator
def test_single_tet(advance):
    from neuron_sim.fem.material.fem_viscoelastic import kernel

    reference = np.array([[0, 0, 0], [1, 0, 0], [.25, 1.5, 0], [0, -.5, 1.25]], np.float32)
    tets = TETS[:1]
    program = kernel.build(reference, tets, G=2)
    current = np.tile(reference, (7, 1, 1))
    current[:, 1, 0] += np.arange(7, dtype=np.float32) / 16
    args = (current, np.zeros((7, 1, 3, 3), np.float32), *MATERIAL[:, :1], .09375)
    actual = advance(program, *args)
    _kernel_check(actual, numpy_ref(reference, tets, *args), tets, 1)
    np.testing.assert_array_equal(actual.nodal_force, actual.element_force[:, 0])
