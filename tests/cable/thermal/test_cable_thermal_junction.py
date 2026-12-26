"""Independent temperature equations and per-branch energy balances.

Run the same dynamic networks in NKI and trn2 instruction simulation.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_thermal_junction import reference as numpy_ref
from neuron_sim.cable.thermal.cable_thermal_junction.reference import run
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, reference, scale=None):
    assert actual.shape == reference.shape
    if scale is None:
        scale = abs(reference)
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert np.max(ratio, initial=0) <= 1, ratio


@pytest.mark.parametrize('fixed', [False, True])
def test_two_branches(dtype, fixed):
    nodes = np.array([[24, 0], [0, 24]], dtype=dtype)
    center = np.full((2, 1), 12, dtype=dtype)
    result = run(nodes, center, [[1, 0], [0, 0]], 2, 3, 1, 0.5, fixed=fixed)
    heat = np.array([[-1, 1], [1, -1]], dtype=float) * (6 if fixed else 4.8)
    stored = np.zeros_like(nodes) if fixed else heat
    for field, expected in zip(result, (nodes + stored / 2, center, heat, stored, center * 0,
                                        heat if fixed else nodes * 0), strict=True):
        assert field.dtype == dtype
        check(field, expected.astype(float))


def test_three_branches(dtype):
    nodes = np.array([[20, 2, 14]], dtype=dtype)
    center = np.array([[8]], dtype=dtype)
    result = run(nodes, center, [[2, 0], [0, 0], [1, 0]], [2, 1, 4], 3,
                 [2, 0.5, 1], 1, fixed=[False, False, True])
    target = (3 * 8 + 14 / 2 + 20 + 2 / 2) / (3 + 0.5 + 1 + 0.5)
    heat = np.array([[(14 - target) / 2, 20 - target, (2 - target) / 2]])
    check(result.branch_heat, heat)
    check(result.junction_temperature, np.array([[target]]))
    check(result.junction_heat, np.array([[3 * (target - 8)]]))
    check(result.temperature, np.array([[20 - heat[0, 1] / 2, 2 - heat[0, 2], 14]]))
    check(result.external_heat, np.array([[heat[0, 0], 0, 0]]))


@pytest.mark.parametrize('mode', ['equal', 'open', 'insulated', 'empty'])
def test_no_exchange(dtype, mode):
    nodes = np.array([[7, 7] if mode == 'equal' else [-0., 13]], dtype=dtype)
    center = np.array([[7]], dtype=dtype)
    pairs = np.array([[0, 0], [1, 0]])[:0 if mode == 'empty' else 2]
    result = run(nodes, center, pairs, 2, 1, np.inf if mode == 'insulated' else 1, 1, mode != 'open')
    assert result.temperature.tobytes() == nodes.tobytes()
    assert result.junction_temperature.tobytes() == center.tobytes()
    assert result.branch_heat.shape == (1, len(pairs))
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def reference(nodes, centers, pairs, capacity, resistance, dt, active, fixed):
    old = np.concatenate((nodes, centers)).astype(np.longdouble)
    capacity = capacity.astype(np.longdouble)
    matrix = np.diag(capacity)
    rhs = capacity * old
    weights = np.where(active, dt / resistance.astype(np.longdouble), 0)
    for (node, center), weight in zip(pairs, weights, strict=True):
        other = len(nodes) + center
        matrix[node, node] += weight
        matrix[other, other] += weight
        matrix[node, other] -= weight
        matrix[other, node] -= weight
    for node in np.flatnonzero(fixed):
        matrix[node] = 0
        matrix[node, node] = 1
        rhs[node] = old[node]
    for pivot in range(len(old)):
        rhs[pivot] /= matrix[pivot, pivot]
        matrix[pivot] /= matrix[pivot, pivot]
        factors = matrix[:, pivot].copy()
        factors[pivot] = 0
        rhs -= factors * rhs[pivot]
        matrix -= factors[:, None] * matrix[pivot]
    final = rhs
    source, target = pairs.T
    hot = final[source]
    cold = final[len(nodes) + target]
    heat = weights * (hot - cold)
    external = np.where(fixed[source], heat, 0)
    return final, heat, external, weights * (abs(hot) + abs(cold))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('reservoir', [False, True])
def test_network(dtype, nenv, reservoir):
    rng = np.random.default_rng(4209)
    pairs = np.tile([[2, 1], [0, 0], [1, 1], [2, 0], [0, 1], [2, 0]], (nenv, 1, 1))
    nodes = rng.uniform(2, 40, (nenv, 4)).astype(dtype)
    centers = rng.uniform(5, 25, (nenv, 2)).astype(dtype)
    capacity = rng.uniform(0.75, 5, (nenv, 6)).astype(dtype)
    resistance = rng.uniform(0.5, 3, (nenv, 6)).astype(dtype)
    dt = rng.uniform(0.25, 1, (nenv, 1)).astype(dtype)
    fixed = np.zeros_like(nodes, dtype=bool)
    fixed[:, 0] = reservoir
    active = np.ones_like(resistance, dtype=bool)
    for step in range(3):
        if step == 1:
            active[::2, 2] = False
            resistance[1::2, 0] = np.inf
            pairs[-1, 3] = [1, 0]
        if step == 2:
            active[:, 2] = True
            centers[-1, 1] = 48
            nodes[-1, 2] = 3
        before = np.column_stack((nodes, centers)).astype(float)
        result = run(nodes, centers, pairs, capacity[:, :4], capacity[:, 4:], resistance, dt, active, fixed)
        np.testing.assert_array_equal(np.column_stack((nodes, centers)), before)
        for field in result:
            assert field.dtype == dtype
        np.testing.assert_array_equal(result.temperature[fixed], nodes[fixed])
        np.testing.assert_array_equal(result.temperature[:, 3], nodes[:, 3])
        np.testing.assert_array_equal(result.branch_heat[~active | np.isinf(resistance)], 0)
        np.testing.assert_array_equal(result.node_heat[fixed], 0)
        for env in range(nenv):
            cap = capacity[env].astype(float)
            final, heat, external, scale = reference(
                nodes[env], centers[env], pairs[env], cap, resistance[env].astype(float),
                float(dt[env, 0]), active[env], fixed[env])
            check(result.temperature[env], final[:4])
            check(result.junction_temperature[env], final[4:])
            check(result.branch_heat[env], heat, scale)
            check(result.external_heat[env], external, np.where(fixed[env, pairs[env, :, 0]], scale, 0))
            stored = np.concatenate((result.node_heat[env], result.junction_heat[env]))
            source, target = pairs[env].T
            ledger = np.zeros_like(final)
            terms = np.zeros_like(final)
            for index in range(6):
                contributions = -heat[source == index] if index < 4 else heat[target == index - 4]
                ledger[index] = contributions.sum()
                terms[index] = abs(contributions).sum()
            ledger[:4][fixed[env]] = 0
            check(stored, ledger, terms)
            check(stored.sum(), external.sum(), abs(heat).sum() * 2)
            updated = np.concatenate((result.temperature[env], result.junction_temperature[env]))
            energy_change = ((updated - before[env]) * cap).sum().astype(dtype)
            check(energy_change, external.sum(), cap @ (abs(final) + abs(before[env])) + abs(external).sum())
            if not reservoir:
                np.testing.assert_array_equal(result.external_heat[env], 0)
        nodes, centers = result.temperature, result.junction_temperature


def test_local_reset_and_reconnect(dtype):
    nodes = np.full((129, 2), 10, dtype=dtype)
    centers = np.full((129, 1), 2, dtype=dtype)
    pairs = [[0, 0], [1, 0]]
    first = run(nodes, centers, pairs, 1, 2, 1, 1)
    active = np.ones((129, 2), dtype=bool)
    active[-1] = False
    first.temperature[-1] = [4, 16]
    first.junction_temperature[-1] = 10
    second = run(first.temperature, first.junction_temperature, pairs, 1, 2, 1, 1, active)
    np.testing.assert_array_equal(second.temperature[-1], [4, 16])
    np.testing.assert_array_equal(second.junction_temperature[-1], [10])
    third = run(second.temperature, second.junction_temperature, pairs, 1, 2, 1, 1)
    np.testing.assert_array_equal(third.temperature[-1], [7, 13])
    np.testing.assert_array_equal(third.branch_heat[-1], [-3, 3])
    check(third.temperature[:-1], np.full((128, 2), 6 + 4 / 27))
    check(third.junction_temperature[:-1], np.full((128, 1), 6 - 4 / 27))


@pytest.mark.parametrize('field,value', [('node_capacity', 0), ('junction_capacity', -1),
                                         ('resistance', np.nan), ('resistance', 0), ('dt', np.inf),
                                         ('branches', [[-1, 0]]), ('branches', [[0, 1]]), ('connected', 1)])
def test_invalid(dtype, field, value):
    state = np.ones((1, 1), dtype=dtype)
    inputs = dict(branches=[[0, 0]], node_capacity=1, junction_capacity=1, resistance=1, dt=1)
    inputs[field] = value
    with pytest.raises(ValueError):
        run(state, state, **inputs)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.thermal.cable_thermal_junction import kernel as device

    if request.param == 'nki':
        return device.run
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()
    launches = count()

    def compiled(*args):
        data = device.pack(*args)
        kernel = device.build(data.temperature.shape[1], data.junction_temperature.shape[1], data.branches.shape[1])
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        pieces = {name: [] for name in kernel.output_names}
        for batch in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            for name, tile in zip(kernel.output_names, outputs, strict=True):
                assert tile.dtype == np.float32 and tile.shape == (128, 1, getattr(data, name).shape[1], 1)
                pieces[name].append(tile[:, 0, :, 0])
        return device.CableThermalJunction(*(np.concatenate(pieces[name])[:data.nenv] if name in pieces
                                            else getattr(data, name) for name in kernel.writes))

    return compiled


def _check(actual, reference, before, pairs, active, fixed, dt, resistance, steps):
    env = np.arange(len(pairs))[:, None]
    node, junction = pairs[..., 0], pairs[..., 1]
    anchored = fixed[env, node]
    branch_scale = np.where(active, dt.astype(float) / resistance, 0) * (
        abs(reference.temperature[env, node].astype(float)) + abs(reference.junction_temperature[env, junction]))
    scales = {'branch_heat': branch_scale, 'external_heat': np.where(anchored, branch_scale, 0)}
    for state, ledger, index, moving in (
        ('temperature', 'node_heat', node, active & ~anchored),
        ('junction_temperature', 'junction_heat', junction, active),
    ):
        old = getattr(before, state)
        scales[ledger] = np.zeros(old.shape, float)
        np.add.at(scales[ledger], (env, index), np.where(moving, abs(reference.branch_heat), 0))
        touched = np.zeros_like(old, bool)
        np.logical_or.at(touched, (env, index), moving)
        assert getattr(actual, state)[~touched].tobytes() == old[~touched].tobytes()
        np.testing.assert_array_equal(getattr(actual, ledger)[~touched], 0)
    np.testing.assert_array_equal(actual.branch_heat[~active], 0)
    np.testing.assert_array_equal(actual.external_heat[~anchored | ~active], 0)
    for name, got, want in zip(reference._fields, actual, reference, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        bound = 16 * np.finfo(np.float32).eps * (scales.get(name, abs(want.astype(float))) + 1)
        error = abs(got.astype(float) - want)
        ratio = error / (bound * (steps if name in scales else 1))
        assert ratio.max(initial=0) <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
def test_single_branch_broadcast(execute):
    nodes = np.array([[18], [2], [-0.]], np.float32)
    centers = np.array([[2], [18], [-0.]], np.float32)
    args = nodes, centers, [[0, 0]], 2, 2, 1, 1
    expected = numpy_ref.run(*args)
    actual = execute(*args)
    np.testing.assert_array_equal(actual.branch_heat[:, 0], [8, -8, 0])
    np.testing.assert_array_equal(actual.node_heat, -actual.branch_heat)
    np.testing.assert_array_equal(actual.junction_heat, actual.branch_heat)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
    assert np.signbit(actual.temperature[-1, 0]) and np.signbit(actual.junction_temperature[-1, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', [
    ('opposing', 1), ('capacity', 7), ('insulated', 7), ('fixed', 7), ('parallel', 1),
    ('rewire', 7), ('continuous', 7), ('tail', 129), ('empty', 1),
])
def test_exchange(execute, case, nenv, monkeypatch):
    from neuron_sim.cable.thermal.cable_thermal_junction import kernel as device

    rng = np.random.default_rng(142)
    nodes = rng.uniform(2, 40, (nenv, 4)).astype('f')
    centers = rng.uniform(5, 25, (nenv, 2)).astype('f')
    capacity = rng.uniform(0.75, 5, (nenv, 6)).astype('f')
    dt = rng.uniform(0.25, 1, (nenv, 1)).astype('f')
    edges = [[0, 0], [1, 0], [2, 0]]
    fixed = np.zeros_like(nodes, bool)
    if case == 'opposing':
        nodes[0, :3], centers[0, 0] = [24, 0, 12], 12
        capacity.fill(2)
        dt.fill(0.5)
    if case == 'empty':
        edges = []
    if case == 'capacity':
        capacity[:, :3] = [0.25, 4, 32]
    if case in ('parallel', 'rewire', 'tail'):
        edges.extend([[2, 1], [0, 0], [1, 1]])
    if case == 'fixed':
        nodes[:, :2] = [40, -3]
        fixed[:, :2] = True
    if case in ('rewire', 'tail'):
        fixed[::2, 0] = True
    pairs = np.tile(np.array(edges, np.int32).reshape(-1, 2), (nenv, 1, 1))
    resistance = rng.uniform(0.5, 3, pairs.shape[:2]).astype('f')
    connected = np.ones_like(resistance, bool)
    if case == 'opposing':
        resistance.fill(1)
    if case == 'insulated':
        nodes[:, 0] = -0.
        resistance[:, 0] = np.inf
        resistance[::2] = np.inf
    if case == 'tail':
        pairs[-1, 1] = [3, 1]
        connected[::3, 2] = False
        resistance[1::3, 3] = np.inf
    expected_state = nodes.copy(), centers.copy()
    for step in range(3 if case in ('continuous', 'rewire') else 1):
        if case == 'rewire' and step == 1:
            connected[::2, 1] = False
            connected[-1] = False
            pairs[1::2, 0] = [3, 1]
            resistance[1::2, 3] = np.inf
        if case == 'rewire' and step == 2:
            connected[:] = True
            centers[-1, 0] = expected_state[1][-1, 0] = 48
        params = pairs, capacity[:, :4], capacity[:, 4:], resistance, dt, connected, fixed
        expected = numpy_ref.run(*expected_state, *params)
        before = device.pack(nodes.copy(), centers.copy(), *params)
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('device called the reference'))
            actual = execute(nodes, centers, *params)
        np.testing.assert_array_equal(nodes, before.temperature)
        np.testing.assert_array_equal(centers, before.junction_temperature)
        _check(actual, expected, before, pairs, connected & np.isfinite(resistance), fixed, dt, resistance, step + 1)
        if case == 'opposing':
            assert actual.branch_heat[0, 0] > 0 > actual.branch_heat[0, 1]
        if case == 'fixed':
            assert (actual.external_heat[:, 0] > 0).all() and (actual.external_heat[:, 1] < 0).all()
        nodes, centers = actual[:2]
        expected_state = expected[:2]
