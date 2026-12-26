"""The same thermal frames through NKI and lowered trn2 instructions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_implicit_heat.reference import fem_implicit_heat
from neuron_sim.fem.thermal.fem_implicit_heat.reference import fem_implicit_heat as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def unit(dtype):
    return np.vstack((np.zeros(3), np.eye(3))).astype(dtype), np.array([[0, 1, 2, 3]])


def _reference_check(actual, expected, scale=None, rounds=1):
    expected = np.asarray(expected, dtype=np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def _dense(reference, tets, conductivity, capacity, source, active, old, fixed, target, dt, iterations):
    count = len(old)
    matrix = np.zeros((count, count))
    mass = np.zeros(count)
    load = np.zeros(count)
    for index in np.flatnonzero(active):
        corners = tets[index]
        affine = np.column_stack((np.ones(4), reference[corners]))
        volume = abs(np.linalg.det(affine)) / 6
        derivatives = np.linalg.inv(affine)[1:]
        matrix[np.ix_(corners, corners)] += volume * conductivity[index] * (derivatives.T @ derivatives)
        mass[corners] += volume * capacity[index] / 4
        load[corners] += volume * source[index] / 4
    system = np.diag(mass) + dt * matrix
    rhs = mass * old + dt * load
    result = old.astype(np.float64)
    result[fixed] = target[fixed]
    free = ~fixed & (system.diagonal() > 0)
    reduced = system[np.ix_(free, free)]
    forcing = rhs[free] - system[np.ix_(free, ~free)] @ result[~free]
    for _ in range(iterations):
        result[free] += 0.25 * (forcing - reduced @ result[free]) / reduced.diagonal()
    defect = rhs - system @ result
    scale = abs(system) @ abs(result) + abs(rhs)
    return mass, result, np.where(fixed, -defect, 0), np.where(fixed, 0, defect), scale


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5, 17])
def test_dense_shared_face(dtype, nenv, iterations):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 2], [3, 2, 1]], dtype)
    tets = np.array([[0, 2, 1, 3], [1, 2, 3, 4]])
    rng = np.random.default_rng(43017)
    conductivity, capacity = rng.uniform(0.25, 4, (2, nenv, 2)).astype(dtype)
    source = rng.uniform(-3, 5, (nenv, 2)).astype(dtype)
    active = rng.random((nenv, 2)) > 0.2
    active[0] = True
    old, target = rng.uniform(1, 15, (2, nenv, 6)).astype(dtype)
    fixed = rng.random(old.shape) < 0.3
    fixed[:, [0, 4, 5]] = [True, True, False]
    fixed[0, 1:4] = False
    dt = rng.uniform(0.01, 2, nenv).astype(dtype)
    result = fem_implicit_heat(reference, tets, conductivity, capacity, old, dt, iterations,
                               source=source, fixed=fixed, fixed_temperature=target, active=active)
    for field in result:
        assert field.dtype == dtype and field.shape == old.shape
    assert result.temperature[fixed].tobytes() == target[fixed].tobytes()
    assert result.temperature[:, 5].tobytes() == old[:, 5].tobytes()
    assert not result.boundary_heat[~fixed].any() and not result.residual[fixed].any()
    for env in range(nenv):
        expected = _dense(reference, tets, conductivity[env], capacity[env], source[env], active[env],
                          old[env], fixed[env], target[env], float(dt[env]), iterations)
        _reference_check(result.nodal_capacity[env], expected[0])
        _reference_check(result.temperature[env], expected[1])
        _reference_check(result.boundary_heat[env], expected[2], expected[4], max(1, iterations))
        _reference_check(result.residual[env], expected[3], expected[4], max(1, iterations))


def test_first_sweep_elimination_and_storage(unit, dtype):
    old = np.zeros((1, 4), dtype)
    result = fem_implicit_heat(*unit, 6, 24, old, 1, 1, fixed=[False, True, True, True],
                               fixed_temperature=[0, 8, 0, 0])
    np.testing.assert_array_equal(result.nodal_capacity, [[1, 1, 1, 1]])
    np.testing.assert_array_equal(result.temperature, [[0.5, 8, 0, 0]])
    np.testing.assert_array_equal(result.boundary_heat, [[0, 15.5, -0.5, -0.5]])
    np.testing.assert_array_equal(result.residual, [[6, 0, 0, 0]])
    assert not old.any()


def test_massless_steady_direction(unit, dtype):
    old = np.array([[1, 12, 0, 0]], dtype)
    result = fem_implicit_heat(*unit, 6, 0, old, 0.5, 150, fixed=[False, True, True, True])
    _reference_check(result.temperature, [[4, 12, 0, 0]])
    _reference_check(result.boundary_heat, [[0, 4, -2, -2]])
    _reference_check(result.residual, [[0, 0, 0, 0]], np.array([[12, 0, 0, 0]]), 150)
    assert result.boundary_heat[0, 1] > 0 > result.boundary_heat[0, 2]


def test_insulated_transient(unit, dtype):
    old = np.array([[7, 3, 3, 3], [5, 5, 5, 5]], dtype)
    result = fem_implicit_heat(*unit, 6, 24, old, 0.25, 180)
    _reference_check(result.temperature, [[5.5, 3.5, 3.5, 3.5], [5, 5, 5, 5]])
    _reference_check(result.temperature.sum(axis=1), [16, 20])
    assert result.temperature[1].tobytes() == old[1].tobytes()
    assert not result.boundary_heat.any()


def test_source_and_zero_step(unit, dtype):
    old = np.array([[1, 2, 3, 4], [-0., 1, 2, 3]], dtype)
    result = fem_implicit_heat(*unit, 0, 24, old, [2, 0], 1, source=48,
                               fixed=[True, False, False, False], fixed_temperature=1)
    np.testing.assert_array_equal(result.temperature[0], [1, 3, 4, 5])
    np.testing.assert_array_equal(result.boundary_heat, [[-4, 0, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(result.residual, [[0, 3, 3, 3], [0, 0, 0, 0]])
    assert result.temperature[1].tobytes() == old[1].tobytes()


def test_zero_diagonal_and_inactive(unit, dtype):
    reference, _ = unit
    tets = np.array([[0, 1, 2, 3], [1, 1, 2, 3]])
    old = np.array([[-0., 2, 3, 4], [7, 2, 3, 1]], dtype)
    with np.errstate(all='raise'):
        result = fem_implicit_heat(reference, tets, [[0, 5], [np.nan, 5]], 0, old, 1, 4,
                                   active=[[True, True], [False, True]], source=24)
    assert result.temperature.tobytes() == old.tobytes()
    assert not result.nodal_capacity.any() and not result.boundary_heat.any()
    np.testing.assert_array_equal(result.residual, [[1, 1, 1, 1], [0, 0, 0, 0]])


def test_empty_mesh(unit, dtype):
    old = np.array([[1, 2, 3, 4]], dtype)
    result = fem_implicit_heat(unit[0], unit[1][:0], 3, 2, old, 1, 2)
    np.testing.assert_array_equal(result.temperature, old)
    assert not any(field.any() for field in (result.nodal_capacity, result.boundary_heat, result.residual))


def test_no_response_preserves_bits(unit, dtype):
    old = np.array([[-0., 1, 2, 3]], dtype)
    result = fem_implicit_heat(*unit, 0, 24, old, 1, 4)
    assert result.temperature.tobytes() == old.tobytes()
    assert not result.residual.any()


@pytest.mark.parametrize('changes', [dict(dt=-1), dict(iterations=1.5), dict(iterations=-1),
                                     dict(heat_capacity=-1), dict(conductivity=-1), dict(source=np.inf)])
def test_invalid_inputs(unit, dtype, changes):
    args = dict(conductivity=1, heat_capacity=1, temperature=np.ones((1, 4), dtype), dt=1, iterations=2)
    with pytest.raises(ValueError):
        fem_implicit_heat(*unit, **(args | changes))


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1.5, 1, 1], [1, 1, 0]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 1, 3, 4], [0, 1, 2, 5], [1, 1, 2, 3]])


def _frame(case, count):
    rng = np.random.default_rng(143 + count)
    old = rng.uniform(-2, 4, (count, len(REFERENCE))).astype(np.float32)
    old[:, -1] = -0.
    fixed = np.zeros_like(old, bool)
    fixed[:, 1] = True
    fixed[1::2, 3] = True
    args = dict(conductivity=rng.uniform(0.1, 3, (count, 2)), heat_capacity=[2, 7],
                source=[3, -1], dt=np.linspace(.1, .6, count, dtype=np.float32), fixed=fixed,
                fixed_temperature=np.arange(6, dtype=np.float32) + 1)
    tets = TETS[:2]
    if case == 'insulated':
        args.update(fixed=False, source=0)
    elif case == 'massless':
        args.update(heat_capacity=0, fixed_temperature=None)
    elif case == 'zero_diagonal':
        args.update(heat_capacity=0, conductivity=0, fixed=False)
    elif case == 'inactive':
        tets = TETS
        active = np.ones((count, 4), bool)
        active[::2, 0] = False
        args.update(active=active, conductivity=np.where(active, [1, 2, np.nan, np.nan], np.nan),
                    heat_capacity=[4, 3, -1, -1], source=2)
    elif case == 'tail':
        args['dt'][::5] = 0
        args['heat_capacity'] = rng.uniform(.1, 5, (count, 2))
        args['active'] = rng.random((count, 2)) > .2
        args['active'][-1] = True
    elif case == 'one_tet':
        tets = TETS[:1]
        args.update(conductivity=6, heat_capacity=24, dt=.25, source=1)
    elif case == 'steady':
        old.fill(-0.)
        args.update(fixed=False, source=0)
    elif case == 'empty':
        tets = TETS[:0]
        args.update(conductivity=1, heat_capacity=1, source=0)
    return tets, old, args


def _kernel_check(actual, expected, fixed, dt, old, iterations):
    fixed = np.broadcast_to(fixed, old.shape)
    stationary = fixed | (np.broadcast_to(dt, (len(old),))[:, None] == 0) | (iterations == 0)
    stationary[:, -1] = True
    assert actual.temperature[stationary].tobytes() == expected.temperature[stationary].tobytes()
    np.testing.assert_array_equal(actual.boundary_heat[~fixed], 0)
    np.testing.assert_array_equal(actual.residual[fixed], 0)
    for name in expected._fields:
        result = getattr(actual, name)
        reference = getattr(expected, name).astype(np.float64)
        assert result.dtype == np.float32 and result.shape == reference.shape
        assert np.isfinite(result).all() and np.isfinite(reference).all()
        error = abs(result - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
        assert ratio.max() <= 1, (name, ratio.max())


def _compiled(program, data, folder, compiler):
    from neuron_sim.fem.thermal.fem_implicit_heat import kernel as heat

    chunks = []
    for batch, inputs in enumerate(program.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](program.function, *inputs, artifacts_dir=str(artifacts),
                                                simulate_compiled=True)
        counts = compiler['instruction_counts'](artifacts)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        assert len(outputs) == 4 and all(tile.shape == program.shapes[2] for tile in outputs)
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    return heat.FemImplicitHeat(*(np.concatenate(parts)[:data.nenv, 0, :, 0] for parts in zip(*chunks, strict=True)))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,iterations', [
    ('zero_sweeps', 7, 0), ('one_tet', 1, 1), ('insulated', 3, 5), ('massless', 7, 4),
    ('zero_diagonal', 3, 2), ('inactive', 9, 3), ('tail', 129, 3), ('continuous', 7, 2), ('empty', 1, 1),
    ('steady', 3, 2),
])
def test_heat(level, case, count, iterations, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_implicit_heat import kernel as heat
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    tets, old, args = _frame(case, count)
    state = old.copy()
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled.namespace()
    for step in range(2 if case == 'continuous' else 1):
        if step:
            args.update(heat_capacity=[9, 1], source=[-2, 4], fixed_temperature=-1., conductivity=[.5, 4])
        expected = numpy_ref(REFERENCE, tets, temperature=old, iterations=iterations, **args)
        if level == 'nki':
            with simulator_only():
                if not step:
                    program = heat.build(REFERENCE, tets, iterations)
                actual = program.run(temperature=state, **args)
        else:
            if not step:
                program = heat.build(REFERENCE, tets, iterations)
            actual = _compiled(program, program.inputs(temperature=state, **args), tmp_path / str(step), compiler)
        assert 0 < program.sbuf_peak <= CAPACITY
        _kernel_check(actual, expected, args['fixed'], args['dt'], old, iterations)
        if case in ('zero_diagonal', 'steady'):
            assert actual.temperature.tobytes() == old.tobytes()
        old, state = expected.temperature, actual.temperature


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['boundary_heat', 'temperature'])
def test_nki_rejects_fault(monkeypatch, fault):
    from neuron_sim.fem.thermal.fem_implicit_heat import kernel as heat

    tets, old, args = _frame('continuous', 7)
    expected = numpy_ref(REFERENCE, tets, temperature=old, iterations=3, **args)
    if fault == 'boundary_heat':
        issue = heat.Context.issue

        def wrong_sign(context, op, dst, left, right=None):
            issue(context, 'copy' if op == 'neg' else op, dst, left, right)

        monkeypatch.setattr(heat.Context, 'issue', wrong_sign)
    else:
        action = heat._action
        frozen = None

        def stale(context, values, tets, geometry, weight, diagonal=False):
            nonlocal frozen
            if not diagonal and frozen is None:
                frozen = context.binary('copy', values)
            return action(context, values if diagonal else frozen, tets, geometry, weight, diagonal)

        monkeypatch.setattr(heat, '_action', stale)
    actual = heat.fem_implicit_heat(REFERENCE, tets, temperature=old, iterations=3, **args)
    with pytest.raises(AssertionError, match=fault):
        _kernel_check(actual, expected, args['fixed'], args['dt'], old, 3)


@pytest.mark.simulator
def test_nki_empty_nodes():
    from neuron_sim.fem.thermal.fem_implicit_heat import kernel as heat

    old = np.empty((3, 0), np.float32)
    result = heat.fem_implicit_heat(REFERENCE[:0], TETS[:0], 1, 1, old, 1, 2)
    assert all(field.shape == old.shape and field.dtype == old.dtype for field in result)
