"""Check the same dynamic heat network in both instruction simulators.

Closed-form pairs and a dense, double-precision thermal network.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.fem_pbd_heat.reference import fem_pbd_heat as reference
from neuron_sim.coupling.deformable.fem_pbd_heat.reference import fem_pbd_heat
from tests.support import compiled as compile_support


def _scene(count):
    rng = np.random.default_rng(152)

    def values(width):
        return rng.uniform(1, 15, (count, width)).astype(np.float32)

    return dict(timestep=values(1).ravel() / 8, fem_temperature=values(6), pbd_temperature=values(5),
                fem_capacity=values(6), pbd_capacity=values(5), tets=np.array([[2, 3, 0, 1], [4, 0, 3, 2]]),
                tet_valid=np.ones((count, 2), bool), owner=np.array([0, 0, 1, 1]),
                fem_weights=np.array([[1, 2, 3, 2], [4, 1, 0, 3], [2, 1, 4, 1], [0, 2, 1, 5]], np.float32) / 8,
                particles=np.array([[0, 2, 1], [2, 1, 3], [3, 0, 1], [1, 2, 0]]),
                pbd_weights=rng.dirichlet([1, 2, 3], (count, 4)).astype(np.float32), resistance=values(4) / 20,
                connection_valid=np.ones((count, 4), bool), fem_fixed=np.zeros((count, 6), bool),
                pbd_fixed=np.zeros((count, 5), bool))


def _compiled(kernel, data, folder):
    from neuron_sim.coupling.deformable.fem_pbd_heat import kernel as device

    compile_trn2 = compile_support.namespace()['compile_trn2']
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, array in zip(kernel.output_names, outputs, strict=True):
            assert array.shape == (128, 1, getattr(data, name).shape[1], 1)
            assert array.dtype == (np.int32 if name == 'active' else np.float32)
        batches.append(outputs)
    fields = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    return device.FemPbdHeat(*(np.concatenate(fields[name])[:data.nenv, 0, :, 0] if name in fields
                               else np.empty_like(getattr(data, name)) for name in kernel.writes))


def _gross(inputs, expected, side):
    gross = np.zeros_like(inputs[side + '_temperature'], dtype=float)
    for env, link in zip(*np.nonzero(expected.active), strict=True):
        if side == 'fem':
            nodes = inputs['tets'][inputs['owner'][link]]
            weights = inputs['fem_weights'][link]
        else:
            nodes = inputs['particles'][link]
            weights = inputs['pbd_weights'][env, link]
        gross[env, nodes] += abs(expected.heat[env, link] * weights)
    return gross


def _check(result, expected, inputs, steps=1):
    assert result._fields == expected._fields
    np.testing.assert_array_equal(result.active, expected.active)
    peak = 0.
    absolute = 0.
    for name in expected._fields[:-1]:
        got, want = getattr(result, name), getattr(expected, name)
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        error = abs(got.astype(float) - want)
        absolute = max(absolute, error.max(initial=0.))
        scale = abs(want.astype(float))
        if name in ('fem_heat', 'pbd_heat', 'fem_fixed_heat', 'pbd_fixed_heat'):
            scale = _gross(inputs, expected, name.split('_')[0])
        rounds = steps if name.endswith('_heat') else 1
        bound = 16 * np.finfo(np.float32).eps * rounds * (scale + 1)
        ratio = (error / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio, np.unravel_index((error / bound).argmax(), got.shape))
        peak = max(peak, ratio)
        if name.endswith('temperature'):
            side = name.split('_')[0]
            exact = inputs[side + '_fixed'] | (getattr(expected, side + '_heat') == 0)
        else:
            exact = want == 0
        np.testing.assert_array_equal(got[exact].view(np.uint32), want[exact].view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('shared', 1), ('cross', 7), ('invalid', 7), ('fixed', 7),
                                       ('steps', 7), ('reuse', 7), ('tail', 129), ('empty', 1)])
def test_exchange(level, case, count, tmp_path):
    from neuron_sim.coupling.deformable.fem_pbd_heat import kernel as device

    inputs = _scene(count)
    if case == 'empty':
        for name in ('tets', 'owner', 'fem_weights', 'particles'):
            inputs[name] = inputs[name][:0]
        for name in ('tet_valid', 'pbd_weights', 'resistance', 'connection_valid'):
            inputs[name] = inputs[name][:, :0]
    elif case == 'shared':
        inputs['owner'][:] = 1
        inputs['resistance'] = .015
        inputs['pbd_heat_limit'] = np.array([.04, .2, .5, .1, 0])
    elif case == 'cross':
        inputs['fem_heat_limit'] = np.array([.1, .3, .6, .25, 0., 0.])
        inputs['pbd_heat_limit'] = .1
    elif case == 'invalid':
        inputs['owner'][:2] = [-1, 2]
        inputs['tet_valid'][::2, 1] = False
        inputs['connection_valid'][:, 2] = False
        inputs['fem_weights'][:2] = np.nan
        inputs['pbd_weights'][:, 2] = np.nan
        inputs['resistance'][:, :3] = np.nan
    elif case == 'fixed':
        for side in ('fem', 'pbd'):
            inputs[side + '_fixed'][:, 1] = True
            inputs[side + '_fixed'][0] = True
            inputs[side + '_capacity'][inputs[side + '_fixed']] = 0
            inputs[side + '_temperature'][:, -1] = -0.
    elif case == 'tail':
        inputs['connection_valid'][::3, 1] = False
        inputs['tet_valid'][-1, 0] = False
        inputs['fem_temperature'][-1] += 30
    kernel = None
    steps = {'steps': 3, 'reuse': 2}.get(case, 1)
    expected = None
    for step in range(steps):
        if case == 'reuse' and step:
            inputs['owner'][:] = [1, 0, 1, 0]
            inputs['tets'] = inputs['tets'][:, ::-1]
            inputs['particles'] = inputs['particles'][:, ::-1]
            inputs['fem_weights'] = inputs['fem_weights'][[2, 3, 0, 1]]
            inputs['pbd_weights'] = inputs['pbd_weights'][:, :, ::-1].copy()
            inputs['timestep'] *= .2
            inputs['resistance'] *= 3
            inputs['fem_heat_limit'] = .3
        model, data = device.prepare(**inputs)
        if kernel is None:
            kernel = device.build(model)
        if level == 'nki':
            with patch.object(device.nki, 'simulate', wraps=device.nki.simulate) as launch:
                if steps == 1:
                    result = device.fem_pbd_heat(**inputs)
                else:
                    state = kernel.simulate(data)
                    result = device.FemPbdHeat(*(getattr(state, name) for name in kernel.writes))
                assert launch.call_count == (count + 127) // 128
        else:
            result = _compiled(kernel, data, tmp_path / str(step))
        reference_inputs = inputs.copy()
        if case == 'steps' and step:
            reference_inputs.update(fem_temperature=expected.fem_temperature,
                                    pbd_temperature=expected.pbd_temperature)
        expected = reference(**reference_inputs)
        _check(result, expected, inputs, step + 1 if case == 'steps' else 1)
        if case == 'cross':
            wrong = reference(**dict(inputs, fem_weights=inputs['fem_weights'][[2, 1, 0, 3]]))
            with pytest.raises(AssertionError):
                _check(result, wrong, inputs)
        if case == 'steps':
            inputs.update(fem_temperature=result.fem_temperature, pbd_temperature=result.pbd_temperature)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    rng = np.random.default_rng(5207)

    def field(size):
        return rng.integers(4, 65, (count, size)).astype(dtype) / 4

    return dict(
        timestep=field(1).ravel() / 8,
        fem_temperature=field(6), pbd_temperature=field(5),
        fem_capacity=field(6), pbd_capacity=field(5),
        fem_fixed=np.zeros((count, 6), bool), pbd_fixed=np.zeros((count, 5), bool),
        fem_heat_limit=np.full((count, 6), np.inf, dtype), pbd_heat_limit=np.full((count, 5), np.inf, dtype),
        tets=np.array([[3, 2, 0, 1], [4, 1, 2, 3]]), tet_valid=np.ones((count, 2), bool),
        owner=np.array([0, 0, 1, 1]), particles=np.array([[1, 2, 0], [3, 1, 2], [0, 3, 1], [2, 0, 3]]),
        fem_weights=np.array([[2, 1, 4, 1], [0, 3, 2, 3], [1, 3, 3, 1], [4, 1, 1, 2]], dtype) / 8,
        pbd_weights=rng.permutation(np.tile(np.array([[1, 2, 5], [3, 1, 4], [2, 4, 2], [6, 2, 0]], dtype),
                                            (count, 1))).reshape(count, 4, 3) / 8,
        resistance=field(4) / 16, connection_valid=np.ones((count, 4), bool),
    )


def dense(data, env):
    def join(key):
        return np.concatenate([data[side + '_' + key][env] for side in ('fem', 'pbd')]).astype(float)

    initial = join('temperature')
    capacity = join('capacity')
    fixed = join('fixed').astype(bool)
    split = data['fem_temperature'].shape[1]
    incidence = np.zeros((len(data['owner']), len(initial)))
    rate = np.zeros(len(incidence))
    for link, cell in enumerate(data['owner']):
        if not (0 <= cell < len(data['tets']) and data['tet_valid'][env, cell] and data['connection_valid'][env, link]):
            continue
        incidence[link, data['tets'][cell]] = data['fem_weights'][link]
        incidence[link, split + data['particles'][link]] = -data['pbd_weights'][env, link]
        rate[link] = float(data['timestep'][env]) / data['resistance'][env, link].item()
    inverse = np.zeros_like(capacity)
    inverse[~fixed] = 1 / capacity[~fixed]
    network = incidence @ np.diag(inverse) @ incidence.T @ np.diag(rate)
    flux = (np.diag(rate) @ (incidence @ initial)) / np.maximum(1, network.sum(axis=1))
    demand = abs(incidence.T @ np.diag(flux)).sum(axis=1)
    budget = join('heat_limit')
    factors = np.ones_like(flux)
    for node in np.flatnonzero(demand > budget):
        for link in np.flatnonzero(incidence[:, node]):
            factors[link] = min(factors[link], budget[node] / demand[node])
    flux *= factors
    incoming = -incidence.T @ flux
    return dict(active=rate > 0, fem_anchor=incidence[:, :split] @ initial[:split],
                pbd_anchor=-incidence[:, split:] @ initial[split:], heat=flux, incoming=incoming,
                reaction=-fixed.astype(float) * incoming, final=initial + inverse * incoming,
                gross=abs(incidence.T) @ abs(flux))


def check(actual, expected, magnitude=None):
    assert actual.shape == expected.shape
    scale = abs(expected) if magnitude is None else magnitude
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    peak = (abs(actual.astype(float) - expected) / bound).max(initial=0)
    assert peak <= 1


def verify(data):
    expected = [dense(data, env) for env in range(len(data['fem_temperature']))]
    ref = {key: np.stack([item[key] for item in expected]) for key in expected[0]}
    result = fem_pbd_heat(**data)
    dtype = data['fem_temperature'].dtype
    assert all(field.dtype == dtype for field in result[:-1])
    np.testing.assert_array_equal(result.active, ref['active'], strict=True)
    for name in ('fem_anchor', 'pbd_anchor', 'heat'):
        actual = getattr(result, name)
        check(actual, ref[name])
        assert not actual[~result.active].any()
    initial = np.hstack((data['fem_temperature'], data['pbd_temperature']))
    capacity = np.hstack((data['fem_capacity'], data['pbd_capacity'])).astype(float)
    final = np.hstack(result[:2])
    incoming = np.hstack(result[2:4])
    reaction = np.hstack(result[4:6])
    check(final, ref['final'])
    check(incoming, ref['incoming'], ref['gross'])
    check(reaction, ref['reaction'], ref['gross'])
    fixed = np.hstack((data['fem_fixed'], data['pbd_fixed']))
    static = fixed | (ref['gross'] == 0)
    assert final[static].tobytes() == initial[static].tobytes()
    np.testing.assert_array_equal(reaction[fixed], -incoming[fixed])
    assert not reaction[~fixed].any()
    eps = 16 * np.finfo(dtype).eps
    assert np.all(abs(incoming.sum(axis=1, dtype=float)) <= eps * (1 + ref['gross'].sum(axis=1)))
    stored = (final.astype(float) - initial) * capacity
    residual = (stored - reaction).sum(axis=1)
    terms = capacity * (abs(initial) + abs(ref['final'])) + abs(ref['reaction'])
    assert np.all(abs(residual) <= eps * (1 + terms.sum(axis=1)))
    return result


@pytest.mark.parametrize('dt, expected', [(0.25, 1), (8, 16)])
def test_single_pair(dtype, dt, expected):
    data = scene(dtype)
    data['connection_valid'][:, 1:] = False
    data['timestep'][:] = dt
    data['resistance'][:] = 2
    data['fem_temperature'][:] = 12
    data['pbd_temperature'][:] = 4
    data['fem_weights'][0] = [0.5, 0, 0.5, 0]
    data['pbd_weights'][0, 0] = [0, 0.5, 0.5]
    data['fem_capacity'][:] = data['pbd_capacity'][:] = 2
    result = verify(data)
    assert result.heat[0, 0] == expected
    assert result.fem_temperature[0, 3] == 12 - expected / 4
    assert result.pbd_temperature[0, 2] == 4 + expected / 4


def test_weighted_pair(dtype):
    data = scene(dtype)
    data['connection_valid'][:, 1:] = False
    data['fem_temperature'][0] = [10, 20, 30, 40, 50, 60]
    data['pbd_temperature'][0] = [2, 6, 4, 8, 10]
    data['fem_weights'][0] = [0.1, 0.2, 0.3, 0.4]
    data['pbd_weights'][0, 0] = [0.2, 0.3, 0.5]
    data['timestep'][:] = 0.25
    data['resistance'][:] = 2
    result = verify(data)
    check(result.fem_anchor[:, 0], np.array([21.0]))
    check(result.pbd_anchor[:, 0], np.array([3.4]))
    check(result.heat[:, 0], np.array([2.2]))
    check(result.fem_heat[0], np.array([-0.66, -0.88, -0.44, -0.22, 0, 0]))
    check(result.pbd_heat[0], np.array([1.1, 0.44, 0.66, 0, 0]))


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('limited', [True, False])
def test_shared_network(dtype, count, limited):
    data = scene(dtype, count)
    data['tet_valid'][1::5, 1] = False
    data['connection_valid'][2::3, 0] = False
    data['fem_fixed'][::3, 2] = True
    data['pbd_fixed'][1::2, 0] = True
    if limited:
        data['fem_heat_limit'][:, 1] = 0.75
        data['pbd_heat_limit'][:, 3] = 0.25
    verify(data)


@pytest.mark.parametrize('side', ['fem', 'pbd', 'both'])
def test_thermostats(dtype, side):
    data = scene(dtype, 7)
    for name in ('fem', 'pbd'):
        if side in (name, 'both'):
            data[name + '_fixed'][:] = True
            data[name + '_capacity'][:] = 0
    result = verify(data)
    assert result.heat.any()


def test_opposing_flows_share_gross_budget(dtype):
    data = scene(dtype)
    data['connection_valid'][:, 2:] = False
    data['fem_weights'][:2] = [1, 0, 0, 0]
    data['pbd_weights'][:, :2] = [1, 0, 0]
    data['fem_temperature'][:] = 10
    data['pbd_temperature'][0, [1, 3]] = [2, 18]
    data['timestep'][:] = data['resistance'][:] = 1
    data['fem_capacity'][:] = data['pbd_capacity'][:] = 8
    data['fem_heat_limit'][0, 3] = 4
    data['pbd_heat_limit'][0, 2] = 0
    np.testing.assert_array_equal(verify(data).heat, [[2, -2, 0, 0]])


def test_shared_equilibrium(dtype):
    data = scene(dtype)
    data['connection_valid'][:, 2:] = False
    data['fem_weights'][:2] = [1, 0, 0, 0]
    data['pbd_weights'][:, :2] = [1, 0, 0]
    data['fem_temperature'][:] = 12
    data['pbd_temperature'][:] = 0
    data['timestep'][:] = 4
    data['resistance'][:] = data['fem_capacity'][:] = data['pbd_capacity'][:] = 1
    result = verify(data)
    np.testing.assert_array_equal(result.heat, [[4, 4, 0, 0]])


def test_inactive_padding(dtype):
    data = scene(dtype, 7)
    data['owner'][:2] = [-1, 2]
    data['fem_weights'][:2] = np.nan
    data['tet_valid'][::2, 1] = False
    data['connection_valid'][:, 2] = False
    data['pbd_weights'][::2] = np.nan
    data['resistance'][:, :3] = np.nan
    verify(data)


def test_continuous(dtype):
    data = scene(dtype, 7)
    data['timestep'][:] = 0.0625
    for step in range(12):
        data['connection_valid'][:, 1] = step % 3 != 0
        result = verify(data)
        data['fem_temperature'], data['pbd_temperature'] = result[:2]


def test_uniform(dtype):
    data = scene(dtype, 7)
    data['fem_temperature'][:] = data['pbd_temperature'][:] = 19
    assert not verify(data).heat.any()


def test_empty(dtype):
    data = scene(dtype)
    for key in ('owner', 'fem_weights', 'particles', 'tets'):
        data[key] = data[key][:0]
    for key in ('pbd_weights', 'connection_valid', 'tet_valid', 'resistance'):
        data[key] = data[key][:, :0]
    assert verify(data).heat.shape == (1, 0)


@pytest.mark.parametrize('key', ['resistance', 'fem_weights', 'pbd_weights', 'fem_capacity', 'timestep'])
def test_invalid_parameters(dtype, key):
    data = scene(dtype)
    data[key][:] = 0
    with pytest.raises(ValueError):
        fem_pbd_heat(**data)
