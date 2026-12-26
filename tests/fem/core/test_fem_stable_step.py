from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_stable_step.reference import fem_stable_step as numpy_ref
from neuron_sim.fem.core.fem_stable_step.reference import fem_stable_step
from tests.support import compiled
from tests.support.chip_probe import resources

KERNEL_PYRAMID = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 1]], np.float32)
KERNEL_TET = np.arange(4)[None]
PAIR = np.arange(8).reshape(2, 4)


def _check(actual, expected):
    assert actual._fields == expected._fields
    peak = 0.
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        target = ref.astype(np.float64)
        ratio = abs(got - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
        assert (ratio <= 1).all(), (name, ratio.max(), ratio.argmax())
        peak = max(peak, float(ratio.max(initial=0)))
        np.testing.assert_array_equal(got[ref == 0], 0, err_msg=name)
    assert (actual.substep_dt <= actual.stable_dt).all()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from nki import _config

    from neuron_sim.fem.core.fem_stable_step import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    launches = []

    def evaluate(position, tets=KERNEL_TET, density=1., lame_lambda=2., lame_mu=1., active=True, dt=.6875,
                 budget=4, safety=1., group=1, program=None):
        kernel = program or fem.build(tets, position.shape[1], G=group)
        assert 0 < kernel.sbuf_peak <= CAPACITY
        start = len(launches)

        def launch(*args):
            folder = tmp_path / str(len(launches))
            launches.append(folder)
            if request.param == 'nki':
                return kernel.simulate_batch(*args)
            helper = compiled.namespace()
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = helper['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                       simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            assert report['instructions']['DMA'] == len(kernel.reads) + len(kernel.writes)
            assert helper['instruction_counts'](folder)['TENSOR_REDUCE'] >= 2
            return outputs

        args = density, lame_lambda, lame_mu, active, dt, budget, safety
        with simulator_only() if request.param == 'nki' else nullcontext():
            actual = kernel.run(position, *args, launch=launch)
        assert len(launches) - start == (len(position) + 128 * group - 1) // (128 * group)
        _check(actual, numpy_ref(position, tets, *args))
        return actual

    return evaluate


def test_budget_edges(run):
    durations = np.array([0, .125, .625, 1, np.nextafter(np.float32(1), np.float32(2)), 1.25], np.float32)
    result = run(np.tile(KERNEL_PYRAMID, (6, 1, 1)), dt=durations, safety=.5)
    np.testing.assert_array_equal(result.substeps, [0, 1, 3, 4, 4, 4])
    np.testing.assert_array_equal(result.insufficient_budget, [False] * 4 + [True] * 2)
    np.testing.assert_array_equal(result.actual_dt[-2:], 1)


@pytest.mark.parametrize('budget', [3, 4])
def test_rounded_capacity(run, budget):
    result = run(KERNEL_PYRAMID[None], density=4, safety=.001, dt=.0030000003, budget=budget)
    assert result.substeps.item() == budget
    assert result.insufficient_budget.item() == (budget == 3)


def test_exact_integer_limit(run):
    result = run(np.tile(KERNEL_PYRAMID, (3, 1, 1)), dt=[2**23 - .5, 2**23, 2**24], budget=2**24)
    np.testing.assert_array_equal(result.substeps, [2**24 - 1, 2**24, 2**24])


@pytest.mark.simulator
def test_runtime_switch(run):
    from neuron_sim.fem.core.fem_stable_step import kernel as fem

    program = fem.build(PAIR, 8)
    position = np.tile(KERNEL_PYRAMID, (1, 2, 1))
    for density, active, winner in (([1, 1], True, 0), ([4, 1], True, 1), ([4, 1], [True, False], 0)):
        result = run(position, PAIR, density=density, active=active, program=program)
        assert result.limiting_element.item() == winner


def test_winding_and_faces(run):
    tets = np.array([np.roll(KERNEL_TET[0], shift) for shift in range(4)])
    result = run(KERNEL_PYRAMID[None], tets, lame_lambda=-2, lame_mu=5)
    np.testing.assert_array_equal(result.length, 1)
    assert result.limiting_element.item() == 0


def test_degenerate_isolation(run):
    position = np.tile(KERNEL_PYRAMID, (7, 2, 1))
    position[1, 7, 2] = 0
    position[2, 7] = np.nan
    position[3, 7] = np.inf
    position[4] = 0
    active = np.ones((7, 2), bool)
    active[3, 1] = False
    active[5] = False
    result = run(position, PAIR, active=active)
    np.testing.assert_array_equal(result.safe, [True, False, False, True, False, False, True])
    np.testing.assert_array_equal(result.no_active, np.arange(7) == 5)


@pytest.mark.parametrize('field,values', [
    ('density', [1, 0, -1, np.inf, np.nan, 2, 4]),
    ('lame_lambda', [2, -2, -3, np.nan, np.inf, -1, 5]),
    ('lame_mu', [1, 0, -1, np.nan, np.inf, 3, 1]),
])
def test_material_isolation(run, field, values):
    material = np.ones((7, 2), np.float32)
    material[:, 1] = values
    active = np.ones_like(material, bool)
    active[4, 1] = False
    inputs = dict(lame_mu=3., dt=.125)
    inputs[field] = material
    result = run(np.tile(KERNEL_PYRAMID, (7, 2, 1)), PAIR, active=active, **inputs)
    np.testing.assert_array_equal(result.invalid_material[:, 1], [False, True, True, True, False, False, False])


@pytest.mark.parametrize('envs,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_random_shared_nodes(run, envs, group):
    rng = np.random.default_rng(124 + envs)
    tets = np.array([[0, 1, 2, 3], [2, 1, 0, 4], [1, 5, 2, 0]])
    position = np.tile(np.vstack((KERNEL_PYRAMID, [[1, 1, -2], [1, 2, .3]])), (envs, 1, 1))
    position = (position + rng.normal(0, .07, position.shape)).astype(np.float32)
    material = rng.uniform(.5, 6, (3, envs, 3)).astype(np.float32)
    active = rng.random((envs, 3)) > .2
    active[0] = [True, False, False]
    if envs > 1:
        active[-1] = [False, False, True]
    result = run(position, tets, *material, active, rng.uniform(.1, 2, envs), 5, .81, group)
    assert result.limiting_element[-1] == (2 if envs > 1 else 0)


def test_kernel_empty_mesh(run):
    result = run(np.empty((7, 0, 3), np.float32), KERNEL_TET[:0])
    assert result.no_active.all() and not result.safe.any()


def test_kernel_regular_tetrahedron(run):
    vertices = np.array([[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]], np.float32)
    result = run(vertices, density=4, lame_lambda=3, lame_mu=2, safety=.75, dt=10, budget=1)
    assert abs(result.actual_dt.item() - 6 / np.sqrt(21)) < 16 * np.finfo(np.float32).eps


@pytest.mark.simulator
def test_nki_mutated_reduction(monkeypatch):
    from neuron_sim.fem.core.fem_stable_step import kernel as fem

    issue = fem.Context.issue

    def wrong(self, op, dest, source, *args):
        if op == 'min_cols' and source.shape == (1, len(PAIR)):
            op = 'sum_cols'
        return issue(self, op, dest, source, *args)

    monkeypatch.setattr(fem.Context, 'issue', wrong)
    args = np.tile(KERNEL_PYRAMID, (1, 2, 1)), PAIR, [4, 1], 2, 1, True, .6875, 4
    expected = numpy_ref(*args)
    actual = fem.fem_stable_step(*args)
    with pytest.raises(AssertionError, match='stable_dt'):
        _check(actual, expected)


TET = np.array([[0, 1, 2, 3]])
PYRAMID = [[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 1]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    ratio = np.abs(actual.astype(np.float64) - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('scale, stiffness, density', [(1, 1, 1), (0.125, 1, 1), (4, 9, 1), (1, 9, 1), (1, 1, 16)])
def test_regular_tetrahedron(dtype, scale, stiffness, density):
    vertices = np.array([[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]], dtype=dtype)
    result = fem_stable_step(vertices * scale, TET, density, 3 * stiffness, 2 * stiffness, True, 0.01, 8, 0.75)
    height = 4 * scale / np.sqrt(3)
    speed = np.sqrt(7 * stiffness / density)
    limit = 0.75 * height / speed
    check(result.length, [[height]], dtype)
    check(result.wave_speed, [[speed]], dtype)
    check(result.element_dt, [[limit]], dtype)
    check(result.stable_dt, [limit], dtype)
    check(result.substep_dt, [0.01], dtype)
    check(result.actual_dt, [0.01], dtype)
    np.testing.assert_array_equal(result.substeps, [1])
    np.testing.assert_array_equal(result.safe, [True])


def test_all_opposite_faces_and_winding(dtype):
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]])
    position = np.array([PYRAMID], dtype=dtype) + [dtype(8), dtype(-4), dtype(2)]
    result = fem_stable_step(position, tets, 1, -2, 5, True, 0.1, 4)
    check(result.length, np.ones((1, 4)), dtype)
    check(result.wave_speed, np.full((1, 4), np.sqrt(8)), dtype)
    np.testing.assert_array_equal(result.invalid_material, False)
    np.testing.assert_array_equal(result.limiting_element, [0])


def test_budget_and_zero_duration(dtype):
    position = np.tile(np.array(PYRAMID, dtype=dtype), (5, 1, 1))
    result = fem_stable_step(position, TET, 1, 2, 1, True, [0, 0.125, 0.625, 1, 1.25], 4, safety=0.5)
    np.testing.assert_array_equal(result.stable_dt, [0.25] * 5)
    np.testing.assert_array_equal(result.substeps, [0, 1, 3, 4, 4])
    check(result.substep_dt, [0, 0.125, 0.625 / 3, 0.25, 0.25], dtype)
    check(result.actual_dt, [0, 0.125, 0.625, 1, 1], dtype)
    np.testing.assert_array_equal(result.insufficient_budget, [False, False, False, False, True])
    np.testing.assert_array_equal(result.safe, [True, True, True, True, False])
    assert np.all(result.substep_dt <= result.stable_dt)


@pytest.mark.parametrize('budget', [3, 4])
def test_duration_beyond_rounded_capacity(dtype, budget):
    limit = dtype(0.001 if dtype == np.float32 else 0.005)
    requested = dtype(0.0030000003 if dtype == np.float32 else 0.015000000000000001)
    position = np.array([PYRAMID], dtype=dtype)
    result = fem_stable_step(position, TET, 4, 2, 1, True, requested, budget, safety=limit)
    np.testing.assert_array_equal(result.substeps, [budget])
    np.testing.assert_array_equal(result.insufficient_budget, [budget == 3])
    np.testing.assert_array_equal(result.safe, [budget == 4])
    np.testing.assert_array_equal(result.actual_dt, [3 * limit if budget == 3 else requested])


@pytest.mark.parametrize('nenv', [7, 129])
def test_limiting_element_switch(dtype, nenv):
    position = np.tile(np.array(PYRAMID * 2, dtype=dtype), (nenv, 1, 1))
    row = np.arange(nenv) % 4
    position[row == 1, 3, 2] = 0.25
    density = np.ones((nenv, 2), dtype=dtype)
    density[row == 2, 1] = 16
    active = np.ones((nenv, 2), dtype=bool)
    active[row == 3, 1] = False
    result = fem_stable_step(position, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), density,
                             [2, 8], [1, 4], active, 0.6875, 4)
    check(result.element_dt, np.array([[0.5, 0.25], [0.125, 0.25], [0.5, 1], [0.5, 0]])[row], dtype)
    check(result.stable_dt, np.array([0.25, 0.125, 0.5, 0.5])[row], dtype)
    np.testing.assert_array_equal(result.limiting_element, (row == 0).astype(int))
    np.testing.assert_array_equal(result.substeps, np.array([3, 4, 2, 2])[row])
    np.testing.assert_array_equal(result.safe, row != 1)
    np.testing.assert_array_equal(result.insufficient_budget, row == 1)
    check(result.actual_dt, np.where(row == 1, 0.5, 0.6875), dtype)
    check(result.substep_dt, np.array([0.6875 / 3, 0.125, 0.34375, 0.34375])[row], dtype)


@pytest.mark.parametrize('density, lam, mu', [(0, 2, 1), (-1, 2, 1), (np.inf, 2, 1), (1, np.nan, 1),
                                              (1, 2, 0), (1, 4, -1), (1, -2, 3), (1, -3, 3)])
def test_invalid_material_blocks_only_active_environment(dtype, density, lam, mu):
    position = np.tile(np.array(PYRAMID, dtype=dtype), (3, 1, 1))
    result = fem_stable_step(position, TET.repeat(2, axis=0), [1, density], [2, lam], [1, mu],
                             [[True, True], [True, False], [False, False]], 1, 2)
    np.testing.assert_array_equal(result.invalid_material, [[False, True], [False, False], [False, False]])
    np.testing.assert_array_equal(result.degenerate, False)
    np.testing.assert_array_equal(result.no_active, [False, False, True])
    np.testing.assert_array_equal(result.safe, [False, True, False])
    np.testing.assert_array_equal(result.insufficient_budget, False)
    np.testing.assert_array_equal(result.limiting_element, [-1, 0, -1])
    np.testing.assert_array_equal(result.substeps, [0, 2, 0])
    np.testing.assert_array_equal(result.actual_dt, [0, 1, 0])
    np.testing.assert_array_equal(result.wave_speed, [[2, 0], [2, 0], [0, 0]])


def test_degenerate_and_inactive(dtype):
    position = np.tile(np.array(PYRAMID + [[1, 1, 0]], dtype=dtype), (4, 1, 1))
    position[1, 4] = np.nan
    position[2, 4] = np.inf
    position[3] = 0
    active = [[True, True], [True, True], [True, False], [True, True]]
    with np.errstate(all='raise'):
        result = fem_stable_step(position, np.array([[0, 1, 2, 3], [0, 1, 2, 4]]), 1, 2, 1, active, 1, 2)
    np.testing.assert_array_equal(result.degenerate, [[False, True], [False, True], [False, False], [True, True]])
    np.testing.assert_array_equal(result.invalid_material, False)
    np.testing.assert_array_equal(result.element_dt[:, 1], 0)
    np.testing.assert_array_equal(result.stable_dt, [0, 0, 0.5, 0])
    np.testing.assert_array_equal(result.safe, [False, False, True, False])
    np.testing.assert_array_equal(result.substep_dt, [0, 0, 0.5, 0])


def test_empty_mesh(dtype):
    result = fem_stable_step(np.empty((7, 0, 3), dtype=dtype), TET[:0], 1, 2, 1, True, 1, 4)
    assert result.element_dt.shape == (7, 0)
    np.testing.assert_array_equal(result.no_active, np.ones(7, dtype=bool))
    np.testing.assert_array_equal(result.safe, False)
    np.testing.assert_array_equal(result.insufficient_budget, False)
    np.testing.assert_array_equal(result.limiting_element, -1)
    for field in (result.stable_dt, result.substeps, result.substep_dt, result.actual_dt):
        np.testing.assert_array_equal(field, np.zeros(7))


@pytest.mark.parametrize('dt, budget, safety', [(-1, 1, 1), (np.nan, 1, 1), (1, 0, 1), (1, 2.5, 1),
                                               (1, 2, 0), (1, 2, 1.1)])
def test_invalid_controls(dt, budget, safety):
    with pytest.raises(ValueError):
        fem_stable_step(np.array([PYRAMID], dtype=float), TET, 1, 2, 1, True, dt, budget, safety)
