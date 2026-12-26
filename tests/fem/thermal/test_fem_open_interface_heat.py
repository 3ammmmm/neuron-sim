"""Analytic opening cycles and an independent parallel-resistor network, then full-field checks of dynamic
binding, loss of contact and conservative scatter.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_open_interface_heat.reference import BoundHeatSide, fem_open_interface_heat
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.max(ratio, initial=0) <= 1


def _side(dtype, value, capacity=2):
    return BoundHeatSide(np.array([[0]]), np.array([[1]], dtype), np.array([[value]], dtype), capacity)


@pytest.mark.parametrize('gap,damage,residual,engaged,conductance', [
    (-1, 0, 0, 4, 2), (0, .5, .25, 4, 1.25), (.5, 0, 0, 3, 1.5),
    (1, .5, .25, 2, .625), (1.5, 1, .5, 1, .25), (0, 1, 0, 4, 0), (0, 1, 1, 4, 2),
])
def test_single_pair(dtype, gap, damage, residual, engaged, conductance):
    result = fem_open_interface_heat(_side(dtype, 2), _side(dtype, 10, 4), gap, damage, 4, 2, .25,
                                     cutoff=2, residual=residual)
    assert all(value.dtype == dtype for value in result)
    for value, expected in zip(result, [2, 10, engaged, conductance, -2 * conductance, 2 * conductance,
                                        -2 * conductance, 2 + conductance, 10 - conductance / 2], strict=True):
        np.testing.assert_array_equal(value, [[expected]])


@pytest.mark.parametrize('gap', [2, 3])
def test_complete_loss(dtype, gap):
    hot, cold = _side(dtype, 30), _side(dtype, -4)
    result = fem_open_interface_heat(hot, cold, gap, .5, 8, 1, .25, cutoff=2, residual=.75)
    for field in result[2:7]:
        np.testing.assert_array_equal(field, [[0]])
    np.testing.assert_array_equal(result.temperature_a, hot.temperature)
    np.testing.assert_array_equal(result.temperature_b, cold.temperature)


def test_reclosure(dtype):
    hot, cold = _side(dtype, 16), _side(dtype, 0)
    history = np.array([[1]], dtype)
    for gap, energy in [(0, 2), (.5, .875), (1, 0), (1.5, 0), (-.25, 1.640625)]:
        result = fem_open_interface_heat(hot, cold, gap, history, 2, 1, .25, cutoff=1, residual=.25)
        np.testing.assert_array_equal(history, [[1]])
        np.testing.assert_array_equal(result.pair_heat, [[energy]])
        np.testing.assert_array_equal(result.temperature_a, hot.temperature - energy / 2)
        np.testing.assert_array_equal(result.temperature_b, cold.temperature + energy / 2)
        hot = hot._replace(temperature=result.temperature_a)
        cold = cold._replace(temperature=result.temperature_b)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_resistor_network(dtype, nenv):
    rng = np.random.default_rng(55055)

    def field(low, high, count):
        return rng.uniform(low, high, (nenv, count)).astype(dtype)

    nodes_a = np.array([[0, 2, 1], [1, 3, 0], [3, 0, 2], [2, 1, 3]])
    nodes_b = np.array([[1, 0, 4, 3], [2, 1, 3, 4], [3, 2, 4, 0], [0, 3, 1, 2]])
    nodes_b = (nodes_b + np.arange(nenv)[:, None, None]) % 5
    weights_a = np.array([[.5, .25, .25], [.125, .25, .625], [.25, .75, 0], [.5, .125, .375]], dtype)
    weights_b = np.array([.125, .25, .125, .5], dtype)
    state, capacity = field(-4, 6, 9), field(1, 3, 9)
    initial = state.astype(float)
    side_a = BoundHeatSide(nodes_a, weights_a, state[:, :4], capacity[:, :4])
    side_b = BoundHeatSide(nodes_b, weights_b, state[:, 4:], capacity[:, 4:])
    gap = field(.1, .9, 4)
    gap[:, 0], gap[:, 3] = -.25, 2
    cutoff = field(1, 1.5, 4)
    damage, residual = field(0, 1, 4), field(0, .5, 4)
    area, resistance, dt = field(.2, 2, 4), field(.5, 3, 4), field(.01, .1, 1)[:, 0]
    result = fem_open_interface_heat(side_a, side_b, gap, damage, area, resistance, dt,
                                     cutoff=cutoff, residual=residual)
    assert all(value.dtype == dtype for value in result)
    np.testing.assert_array_equal(state, initial)
    np.testing.assert_array_equal(result.pair_heat[:, 3], 0)
    interp_a = (np.eye(4)[nodes_a] * weights_a[..., None]).sum(-2)
    for env in range(nenv):
        interp_b = (np.eye(5)[nodes_b[env]] * weights_b[:, None]).sum(-2)
        jump = np.hstack((interp_a, -interp_b))
        patches = np.empty(4)
        branches = np.zeros((4, 2))
        for pair in range(4):
            width, limit, size, loss, retained, rho = (
                float(values[env, pair]) for values in (gap, cutoff, area, damage, residual, resistance)
            )
            patches[pair] = np.interp(width, [0, limit], [size, 0])
            for branch, fraction in enumerate((1 - loss, loss * retained)):
                if patches[pair] * fraction > 0:
                    branches[pair, branch] = 1 / (rho / (patches[pair] * fraction))
        conductance = branches.sum(1)
        exchange = float(dt[env]) * np.diag(conductance) @ jump
        heat = exchange @ initial[env]
        nodal = (-jump.T @ exchange) @ initial[env]
        updated = initial[env] + nodal / capacity[env]
        _reference_check(result.point_temperature_a[env], interp_a @ initial[env, :4])
        _reference_check(result.point_temperature_b[env], interp_b @ initial[env, 4:])
        _reference_check(result.effective_area[env], patches)
        _reference_check(result.conductance[env], conductance)
        _reference_check(result.pair_heat[env], heat)
        for portion, received, temperature, sign in [
            (slice(0, 4), result.nodal_heat_a[env], result.temperature_a[env], -1),
            (slice(4, 9), result.nodal_heat_b[env], result.temperature_b[env], 1),
        ]:
            contributions = abs(jump[:, portion]).T @ abs(heat)
            _reference_check(received, nodal[portion], contributions)
            _reference_check(temperature, updated[portion])
            _reference_check(received.sum(), sign * heat.sum(), contributions.sum())
            stored = capacity[env, portion] * temperature
            original = capacity[env, portion] * initial[env, portion]
            _reference_check(stored.sum() - original.astype(dtype).sum(), sign * heat.sum(),
                             abs(original).sum() + abs(original + nodal[portion]).sum())


@pytest.mark.parametrize('reason', ['unbound', 'insulated', 'zero_area', 'zero_dt', 'uniform'])
def test_no_response(dtype, reason):
    side_a, side_b = _side(dtype, 8, 0), _side(dtype, 8 if reason == 'uniform' else 4, 0)
    if reason == 'unbound':
        side_b = side_b._replace(nodes=np.array([[-1]]))
    result = fem_open_interface_heat(side_a, side_b, 0, 0, 0 if reason == 'zero_area' else 2,
                                     np.inf if reason == 'insulated' else 1, 0 if reason == 'zero_dt' else 1, cutoff=1)
    for field in result[4:7]:
        np.testing.assert_array_equal(field, [[0]])
    np.testing.assert_array_equal(result.temperature_a, side_a.temperature)
    np.testing.assert_array_equal(result.temperature_b, side_b.temperature)


def test_empty(dtype):
    empty = _side(dtype, 2)._replace(nodes=np.empty((0, 3), int), weights=np.empty((0, 3), dtype))
    result = fem_open_interface_heat(empty, empty, 0, 0, 1, 1, 1, cutoff=1)
    assert result.pair_heat.shape == (1, 0)
    np.testing.assert_array_equal(result.temperature_a, empty.temperature)


def test_missing_mesh(dtype):
    missing = BoundHeatSide(np.full((1, 4), -1), np.zeros(4, dtype), np.empty((1, 0), dtype), 0)
    result = fem_open_interface_heat(missing, _side(dtype, 8), 0, 0, 1, 1, 1, cutoff=1)
    assert result.temperature_a.shape == (1, 0)
    np.testing.assert_array_equal(result.effective_area, [[0]])
    np.testing.assert_array_equal(result.temperature_b, [[8]])


@pytest.mark.parametrize('nodes,weights,capacity,error', [
    ([[0, -1]], [.5, .5], 1, IndexError), ([[1]], [1], 1, IndexError),
    ([[0]], [.5], 1, ValueError), ([[0]], [1], 0, ValueError),
])
def test_invalid_side(dtype, nodes, weights, capacity, error):
    side = _side(dtype, 4, capacity)._replace(nodes=np.array(nodes), weights=np.array(weights, dtype))
    with pytest.raises(error):
        fem_open_interface_heat(side, _side(dtype, 1), 0, 0, 1, 1, 1, cutoff=1)


@pytest.mark.parametrize('key,value', [('opening', np.nan), ('damage', 1.1), ('area', -1), ('resistance', 0),
                                       ('dt', -1), ('cutoff', 0), ('residual', -.1)])
def test_invalid_pair(dtype, key, value):
    params = dict(opening=0, damage=0, area=1, resistance=1, dt=1, cutoff=1)
    params[key] = value
    with pytest.raises(ValueError):
        fem_open_interface_heat(_side(dtype, 1), _side(dtype, 2), **params)


def _case(mode, nenv):
    rng = np.random.default_rng(155)
    index = np.arange(nenv)[:, None, None]
    nodes_a = (np.array([[0, 1], [1, 2], [2, 2]]) + index) % 3
    nodes_b = (np.array([[2, 1, 0], [3, 2, 1], [1, 0, 3]]) + 2 * index) % 4
    weights_a = np.broadcast_to([.375, .625], nodes_a.shape).astype(np.float32)
    weights_b = np.broadcast_to([.125, .5, .375], nodes_b.shape).astype(np.float32)
    if mode == 'unbind':
        nodes_a[::2, 0] = -1
        nodes_b[1::2, 1] = -1
        weights_a[::2, 0] = np.nan
        weights_b[1::2, 1] = np.nan
    temp_a = rng.uniform(5, 15, (nenv, 3)).astype(np.float32)
    temp_b = rng.uniform(-5, 3, (nenv, 4)).astype(np.float32)
    if mode == 'reverse':
        temp_b += 25
    side_a = BoundHeatSide(nodes_a, weights_a, temp_a, [2, 3, 4])
    side_b = BoundHeatSide(nodes_b, weights_b, temp_b, rng.uniform(1, 4, temp_b.shape).astype(np.float32))
    gap = rng.uniform(-.2, 1.2, (nenv, 3)).astype(np.float32)
    cutoff = rng.uniform(.65, 1.75, gap.shape).astype(np.float32)
    resistance = np.array([1.5, 2.25, .75], np.float32)
    if mode == 'opening':
        cutoff[:] = 1
        gap[:] = [0, .5, .875]
    elif mode == 'lost':
        cutoff[:] = [1, 1, 2]
        gap[:] = [1, 1.25, 3]
        side_a = side_a._replace(capacity=0)
    elif mode == 'reclosed':
        gap[:] = [-.25, 0, -.75]
    elif mode == 'insulated':
        resistance[1] = np.inf
    damage = rng.uniform(0, 1, gap.shape).astype(np.float32)
    damage[:, 0] = 1
    dt = np.linspace(.01, .125, nenv, dtype=np.float32)
    args = (side_a, side_b, gap, damage, [1, 2, .75], resistance, dt)
    return args, dict(cutoff=cutoff, residual=[.25, .125, 0])


def _kernel_check(actual, expected):
    assert actual._fields == expected._fields
    ratios = {}
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        error = abs(value.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float)))
        ratios[name] = np.max(error / bound, initial=0.)
        assert ratios[name] <= 1, (name, ratios[name])
        np.testing.assert_array_equal(value[reference == 0], 0)
    for nodal, state, ref_nodal, ref_state in zip(actual[5:7], actual[7:], expected[5:7], expected[7:], strict=True):
        idle = ref_nodal == 0
        np.testing.assert_array_equal(nodal[idle].view(np.uint32), ref_nodal[idle].view(np.uint32))
        np.testing.assert_array_equal(state[idle].view(np.uint32), ref_state[idle].view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,nenv', [
    ('opening', 1), ('lost', 7), ('reclosed', 7), ('reverse', 129), ('unbind', 129), ('insulated', 7),
])
def test_full_exchange(level, mode, nenv, tmp_path):
    from neuron_sim.fem.thermal.fem_open_interface_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args, options = _case(mode, nenv)
    expected = fem_open_interface_heat(*args, **options)
    if level == 'nki':
        with simulator_only():
            actual = kernel.fem_open_interface_heat(*args, **options)
    else:
        program = kernel.build(*args[:2], G=2 if nenv > 128 else 1)
        batch, = program.batches(program.inputs(*args, **options))
        tools = compiled.namespace()
        neff, outputs = tools['compile_trn2'](program.function, *batch, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        actual = kernel.FemOpenInterfaceHeat(*(tile.reshape(128 * program.G, -1)[:nenv] for tile in outputs))
    _kernel_check(actual, expected)
    if mode == 'lost':
        for field in actual[2:7]:
            np.testing.assert_array_equal(field, 0)
    elif mode == 'reverse':
        assert actual.nodal_heat_a.max() > 0 and actual.nodal_heat_b.min() < 0
    else:
        assert actual.nodal_heat_a.min() < 0 and actual.nodal_heat_b.max() > 0


@pytest.mark.simulator
def test_reuse_through_loss_and_reclosure():
    from neuron_sim.fem.thermal.fem_open_interface_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    hot = BoundHeatSide(np.array([[0]]), 1, np.array([[16]], np.float32), 2)
    cold = hot._replace(temperature=np.zeros_like(hot.temperature))
    program = kernel.build(hot, cold)
    for gap, energy in [(0, 2), (.5, .875), (1, 0), (1.5, 0), (-.25, 1.640625)]:
        args = (hot, cold, gap, 1, 2, 1, .25)
        with simulator_only():
            actual = program.run(*args, cutoff=1, residual=.25)
        _kernel_check(actual, fem_open_interface_heat(*args, cutoff=1, residual=.25))
        np.testing.assert_array_equal(actual.pair_heat, [[energy]])
        np.testing.assert_array_equal(actual.nodal_heat_a, [[-energy]])
        np.testing.assert_array_equal(actual.nodal_heat_b, [[energy]])
        hot = hot._replace(temperature=actual.temperature_a)
        cold = cold._replace(temperature=actual.temperature_b)


@pytest.mark.simulator
def test_runtime_rebinding():
    from neuron_sim.fem.thermal.fem_open_interface_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args, options = _case('opening', 7)
    program = kernel.build(*args[:2])
    for mode in ('opening', 'unbind', 'reverse'):
        args, options = _case(mode, 7)
        with simulator_only():
            actual = program.run(*args, **options)
        _kernel_check(actual, fem_open_interface_heat(*args, **options))


@pytest.mark.simulator
def test_missing_mesh_and_empty_pairs():
    from neuron_sim.fem.thermal.fem_open_interface_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    missing = BoundHeatSide(np.full((1, 3), -1), np.nan, np.empty((1, 0), np.float32), 0)
    other = BoundHeatSide(np.array([[0]]), 1, np.array([[8]], np.float32), 0)
    args = (missing, other, 0, 0, 1, 1, 1)
    with simulator_only():
        actual = kernel.fem_open_interface_heat(*args, cutoff=1)
    _kernel_check(actual, fem_open_interface_heat(*args, cutoff=1))
    empty = other._replace(nodes=np.empty((0, 1), int))
    args = (empty, empty, 0, 0, 1, 1, 1)
    _kernel_check(kernel.fem_open_interface_heat(*args, cutoff=1), fem_open_interface_heat(*args, cutoff=1))
