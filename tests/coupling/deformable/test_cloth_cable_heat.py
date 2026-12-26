"""Closed-form exchange and independent dense thermal operator checks.

Verify all eight thermal fields in both device simulators.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cloth_cable_heat.reference import cloth_cable_heat
from tests.support import compiled as compile_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def reference_single(dtype):
    return dict(
        cloth_temperature=np.array([[-0., 8, 16]], dtype), cable_temperature=np.array([[20, 12]], dtype),
        bindings=[[0, 1, 2, 0, 1]], weights=[.25, .25, .5], coordinate=.25,
        length=.5, conductivity=3, cloth_capacity=[1, 2, 4], cable_capacity=[3, 6], dt=.5,
    )


@pytest.mark.parametrize('reverse', [False, True])
def test_single_exchange(reference_single, reverse):
    if reverse:
        reference_single.update(bindings=[[0, 1, 2, 1, 0]], coordinate=.75)
    cloth, cable = cloth_cable_heat(**reference_single)
    np.testing.assert_array_equal(cloth.point_temperature, [[10]])
    np.testing.assert_array_equal(cable.point_temperature, [[18]])
    np.testing.assert_array_equal(cloth.point_heat_rate, [[12]])
    np.testing.assert_array_equal(cable.point_heat_rate, [[-12]])
    np.testing.assert_array_equal(cloth.node_heat_rate, [[3, 3, 6]])
    np.testing.assert_array_equal(cable.node_heat_rate, [[-9, -3]])
    np.testing.assert_array_equal(cloth.temperature, [[1.5, 8.75, 16.75]])
    np.testing.assert_array_equal(cable.temperature, [[18.5, 11.75]])


@pytest.mark.parametrize('mode', ['empty', 'broken', 'length', 'conductivity', 'dt', 'balanced'])
def test_no_change(reference_single, mode):
    if mode == 'empty':
        reference_single.update(bindings=np.empty((0, 5), int))
    elif mode == 'broken':
        reference_single.update(active=False, bindings=[[-1, 9, 8, 7, 6]], weights=np.nan, coordinate=np.nan,
                                length=np.nan)
    elif mode == 'balanced':
        reference_single['cable_temperature'][:] = [8, 16]
    else:
        reference_single[mode] = 0
    states = [reference_single[key].copy() for key in ('cloth_temperature', 'cable_temperature')]
    for side, state in zip(cloth_cable_heat(**reference_single), states, strict=True):
        assert side.temperature.tobytes() == state.tobytes()
        assert side.point_temperature.shape == (1, len(reference_single['bindings']))
        if mode != 'dt':
            np.testing.assert_array_equal(side.node_heat_rate, 0)
            np.testing.assert_array_equal(side.point_heat_rate, 0)
        if mode == 'broken':
            np.testing.assert_array_equal(side.point_temperature, 0)
    if mode == 'dt':
        np.testing.assert_array_equal(cloth_cable_heat(**reference_single).cloth.node_heat_rate, [[3, 3, 6]])


def test_overlapping_cancellation(reference_single):
    reference_single.update(bindings=[[0, 1, 2, 0, 1]] * 2, coordinate=[0, 1])
    reference_single['cable_temperature'][:] = [6, 14]
    cloth, cable = cloth_cable_heat(**reference_single)
    np.testing.assert_array_equal(cloth.point_heat_rate, [[-6, 6]])
    np.testing.assert_array_equal(cloth.node_heat_rate, 0)
    np.testing.assert_array_equal(cable.node_heat_rate, [[6, -6]])
    np.testing.assert_array_equal(cable.temperature, [[7, 13.5]])


@pytest.mark.parametrize('nface, nedge', [(1, 4), (8, 2), (2, 8)])
def test_linear_profile_refinement(dtype, nface, nedge):
    count = max(nface, nedge)
    midpoint = (np.arange(count) + .5) / count
    face = (midpoint * nface).astype(int)
    edge = (midpoint * nedge).astype(int)
    bindings = np.column_stack((face, face + 1, face + nface + 1, edge + 1, edge))
    local = midpoint * nface - face
    weights = np.column_stack((1 - local, local, np.zeros(count)))
    cloth = np.zeros((1, 2 * nface + 1), dtype)
    cloth[0, :nface + 1] = np.linspace(2, 6, nface + 1)
    cable = np.linspace(10, 8, nedge + 1, dtype=dtype)[None, :]
    result = cloth_cable_heat(cloth, cable, bindings, weights, edge + 1 - midpoint * nedge,
                              1 / count, 2, 4, 2, .25)
    np.testing.assert_array_equal(result.cloth.point_temperature[0], 2 + 4 * midpoint)
    np.testing.assert_array_equal(result.cable.point_temperature[0], 10 - 2 * midpoint)
    assert result.cloth.node_heat_rate.sum() == 10
    assert result.cable.node_heat_rate.sum() == -10
    assert 4 * (result.cloth.temperature - cloth).sum() == 2.5
    assert 2 * (result.cable.temperature - cable).sum() == -2.5


@pytest.mark.parametrize('nenv, nface, nedge', [(1, 2, 5), (7, 6, 2), (129, 4, 7)])
def test_dense_exchange(dtype, nenv, nface, nedge):
    rng = np.random.default_rng(3207)
    ncloth, ncable = nface + 2, nedge + 1
    count = 2 * max(nface, nedge)
    rows = np.arange(count)
    faces = rows[:, None] % nface + np.arange(3)
    edges = rows[:, None] % nedge + np.arange(2)
    edges[1::2] = edges[1::2, ::-1]
    faces[0, 1] = faces[0, 0]
    edges[-1, 1] = edges[-1, 0]
    bindings = np.column_stack((faces, edges))
    weights = rng.dirichlet([2, 3, 4], (nenv, count)).astype(dtype)
    coordinate = rng.random((nenv, count)).astype(dtype)
    length = rng.uniform(.1, 1, count).astype(dtype)
    conductivity = rng.uniform(.2, 2, (nenv, count)).astype(dtype)
    active = rng.random((nenv, count)) > .2
    active[:, [0, -1]] = True
    interval = rng.uniform(.01, .1, (nenv, 1)).astype(dtype)
    capacity = rng.uniform(1, 6, (nenv, ncloth + ncable)).astype(dtype)
    state = rng.uniform(-3, 6, capacity.shape).astype(dtype)
    initial = state.astype(np.float64)
    result = cloth_cable_heat(
        state[:, :ncloth], state[:, ncloth:], bindings, weights, coordinate, length, conductivity,
        capacity[:, :ncloth], capacity[:, ncloth:], interval, active=active,
    )
    np.testing.assert_array_equal(state, initial)
    for side in result:
        assert all(field.dtype == dtype for field in side)
        np.testing.assert_array_equal(side.point_temperature[~active], 0)
        np.testing.assert_array_equal(side.point_heat_rate[~active], 0)

    ratios = []

    def check(actual, expected, scale=None):
        assert actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
        ratio = abs(np.asarray(actual, np.float64) - expected) / bound
        assert np.all(ratio <= 1), ratio
        ratios.append(np.max(ratio))

    for env in range(nenv):
        operator = np.zeros((count, ncloth + ncable))
        for row in np.flatnonzero(active[env]):
            for node, weight in zip(faces[row], weights[env, row], strict=True):
                operator[row, node] += weight
            fraction = float(coordinate[env, row])
            operator[row, ncloth + edges[row, 0]] += fraction - 1
            operator[row, ncloth + edges[row, 1]] -= fraction
        cloth_point = operator[:, :ncloth] @ initial[env, :ncloth]
        cable_point = -operator[:, ncloth:] @ initial[env, ncloth:]
        gain = length.astype(np.float64) * conductivity[env]
        point_rate = -gain * (operator @ initial[env])
        node_rate = -(operator.T @ np.diag(gain) @ operator) @ initial[env]
        updated = initial[env] + interval[env] * node_rate / capacity[env]
        check(result.cloth.point_temperature[env], cloth_point)
        check(result.cable.point_temperature[env], cable_point)
        for side, sign in zip(result, (1, -1), strict=True):
            check(side.point_heat_rate[env], sign * point_rate, gain * (abs(cloth_point) + abs(cable_point)))
        rates = np.concatenate([side.node_heat_rate[env] for side in result]).astype(np.float64)
        final = np.concatenate([side.temperature[env] for side in result]).astype(np.float64)
        check(rates, node_rate, abs(operator.T) @ abs(point_rate))
        check(final, updated)
        check(rates.sum(), np.float64(0), abs(node_rate).sum())
        change = (final - initial[env]) @ capacity[env]
        check(change, np.float64(0), (abs(initial[env]) + abs(updated)) @ capacity[env])


@pytest.mark.parametrize('field, value, error', [
    ('bindings', [[-1, 1, 2, 0, 1]], IndexError), ('bindings', [[0, 1, 2, 0, 2]], IndexError),
    ('weights', [.5, .25, .125], ValueError), ('weights', [-.5, .75, .75], ValueError),
    ('coordinate', 1.1, ValueError), ('length', -1, ValueError), ('conductivity', np.inf, ValueError),
    ('cloth_capacity', 0, ValueError), ('cable_capacity', np.nan, ValueError), ('dt', -1, ValueError),
    ('active', 1, TypeError),
])
def test_invalid(reference_single, field, value, error):
    reference_single[field] = value
    with pytest.raises(error):
        cloth_cable_heat(**reference_single)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, data: kernel.simulate(data)

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compile_support.fresh()

    def compiled(kernel, data):
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            batches.append(dict(zip(kernel.output_names, outputs, strict=True)))
        updates = {}
        for name in kernel.writes:
            host = getattr(data, name)
            if name not in kernel.output_names:
                assert host.size == 0
                continue
            array = np.concatenate([batch[name] for batch in batches])
            assert array.dtype == np.float32 and array.shape[1:] == (kernel.G, host.shape[1], 1)
            updates[name] = array.reshape(-1, host.shape[1])[:data.nenv]
        return data.replace(**updates)

    return compiled


@pytest.fixture
def kernel_single():
    return dict(cloth_temperature=np.array([[-0., 8, 16]], np.float32),
                cable_temperature=np.array([[20, 12]], np.float32), bindings=[[0, 1, 2, 0, 1]],
                weights=[.25, .25, .5], coordinate=.25, length=.5, conductivity=3,
                cloth_capacity=[1, 2, 4], cable_capacity=[3, 6], dt=.5)


def _check(execute, inputs, kernel=None):
    from neuron_sim.coupling.deformable.cloth_cable_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    model, data = heat.prepare(**inputs)
    if kernel is None:
        kernel = heat.build(model)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    result = execute(kernel, data)
    expected = cloth_cable_heat(**inputs)
    ratios = {}
    for side, reference in zip(expected._fields, expected, strict=True):
        for field, target in zip(reference._fields, reference, strict=True):
            name = side + '_' + field
            actual = getattr(result, name)
            assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
            values = target.astype(np.float64)
            bound = 16 * np.finfo(np.float32).eps * (np.abs(values) + 1)
            ratios[name] = np.max(np.abs(actual - values) / bound, initial=0.)
            assert ratios[name] <= 1, (name, ratios[name])
            if field == 'temperature':
                fixed = (reference.node_heat_rate == 0) | (data.dt == 0)
                assert actual[fixed].tobytes() == getattr(data, name)[fixed].tobytes()
            elif field.startswith('point_'):
                assert actual[~data.active].tobytes() == target[~data.active].tobytes()
            else:
                np.testing.assert_array_equal(actual[target == 0], 0)
    return result


@pytest.mark.simulator
def test_dynamic_frames(execute, kernel_single):
    from neuron_sim.coupling.deformable.cloth_cable_heat import kernel as heat

    kernel = heat.build(heat.prepare(**kernel_single)[0])
    for length, active, rate, final in [(.5, True, 12, [1.5, 8.75, 16.75]), (1., True, 24, [3, 9.5, 17.5]),
                                        (1., False, 0, [-0., 8, 16]), (1., True, 24, [3, 9.5, 17.5])]:
        kernel_single.update(length=length, active=active)
        result = _check(execute, kernel_single, kernel)
        np.testing.assert_array_equal(result.cloth_point_heat_rate, [[rate]])
        np.testing.assert_array_equal(result.cable_point_heat_rate, [[-rate]])
        bound = 16 * np.finfo(np.float32).eps * (np.abs(final) + 1)
        assert np.all(np.abs(result.cloth_temperature - final) <= bound)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['empty', 'padding', 'length', 'dt', 'conductivity', 'balanced'])
def test_no_response(execute, kernel_single, mode):
    if mode == 'empty':
        kernel_single.update(bindings=np.empty((0, 5), int))
    elif mode == 'padding':
        kernel_single.update(active=False, bindings=[[-1, 9, 8, 7, 6]], weights=np.nan, coordinate=np.nan,
                             length=np.nan, conductivity=np.nan)
    elif mode == 'balanced':
        kernel_single['cable_temperature'][:] = [8, 16]
    else:
        kernel_single[mode] = 0
    _check(execute, kernel_single)


@pytest.mark.simulator
def test_eight_on_one_edge(execute, kernel_single):
    midpoint = (np.arange(8) + .5) / 8
    kernel_single.update(bindings=[[0, 1, 2, 1, 0]] * 8, coordinate=1 - midpoint, length=1 / 8,
                         weights=np.column_stack((1 - midpoint, midpoint, np.zeros(8))), conductivity=2,
                         cloth_capacity=4, cable_capacity=2, dt=.25)
    kernel_single['cloth_temperature'][:] = [2, 6, 0]
    kernel_single['cable_temperature'][:] = [10, 8]
    result = _check(execute, kernel_single)
    assert result.cloth_node_heat_rate.sum() == 10
    assert result.cable_node_heat_rate.sum() == -10


@pytest.mark.simulator
def test_repeated_endpoints(execute, kernel_single):
    kernel_single.update(bindings=[[0, 0, 2, 0, 0]], length=.75, coordinate=.625)
    result = _check(execute, kernel_single)
    np.testing.assert_array_equal(result.cable_node_heat_rate, [[-27, 0]])
    np.testing.assert_array_equal(result.cloth_node_heat_rate, [[13.5, 0, 13.5]])


@pytest.mark.simulator
def test_cancellation(execute, kernel_single):
    kernel_single.update(bindings=kernel_single['bindings'] * 2, coordinate=[0, 1])
    kernel_single['cable_temperature'][:] = [6, 14]
    result = _check(execute, kernel_single)
    np.testing.assert_array_equal(result.cloth_node_heat_rate, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_shared_nodes(execute, nenv):
    rng = np.random.default_rng(132)
    bindings = [[0, 1, 2, 0, 1], [1, 2, 3, 2, 1], [3, 2, 3, 0, 0], [2, 0, 1, 1, 0]]
    shape = (nenv, len(bindings))
    active = rng.random(shape) > .3
    active[-1] = [True, False, True, True]
    inputs = dict(cloth_temperature=rng.uniform(-3, 6, (nenv, 5)).astype(np.float32),
                  cable_temperature=rng.uniform(-3, 6, (nenv, 3)).astype(np.float32), bindings=bindings,
                  weights=rng.dirichlet([2, 3, 4], shape), coordinate=rng.random(shape),
                  length=rng.uniform(.1, 1, shape), conductivity=rng.uniform(.2, 2, shape), active=active,
                  cloth_capacity=rng.uniform(1, 6, (nenv, 5)), cable_capacity=rng.uniform(1, 6, (nenv, 3)),
                  dt=rng.uniform(.01, .1, (nenv, 1)))
    _check(execute, inputs)
