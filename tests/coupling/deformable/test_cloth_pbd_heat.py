"""Check all connection and node fields on both NKI execution paths.

Closed-form patches and dense surface quadrature for cloth/PBD conduction.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cloth_pbd_heat.reference import ThermalNodes, cloth_pbd_heat
from tests.support import compiled as compile_support

TOPOLOGY = np.array([[[0, 1, 2], [0, 1, 2]], [[2, 1, 3], [3, 1, 4]], [[0, 1, 2], [2, 2, 4]]], np.int32)
LIMIT = 16 * np.finfo(np.float32).eps


def _inputs(case, nenv):
    rng = np.random.default_rng(153 + nenv)

    def nodes(count, offset):
        shape = (nenv, count)
        return ThermalNodes(rng.uniform(offset, offset + 12, shape).astype(np.float32),
                            rng.uniform(2, 8, shape).astype(np.float32), np.zeros(shape, bool), np.ones(shape, bool))

    cloth, pbd = nodes(4, 45), nodes(5, 6)
    position = np.tile(np.array([[0, 0, 0], [2, 0, .25], [0, 1, 0], [2, 2, -.5]], np.float32), (nenv, 1, 1))
    position[:, 1, 0] += np.arange(nenv, dtype=np.float32) / 64
    weights = rng.uniform(.1, 1, (nenv, 3, 2, 3)).astype(np.float32)
    weights /= weights.sum(-1, keepdims=True)
    fraction = np.tile(np.array([.2, .9, .7], np.float32), (nenv, 1))
    resistance = rng.uniform(.4, 3, fraction.shape).astype(np.float32)
    valid = np.ones(fraction.shape, bool)
    if case == 'stretch':
        position[:, 2, 2] = 3
    elif case == 'detached':
        fraction[::2] = 0
        position[1::2, 0] = position[1::2, 1]
        weights[::2] = resistance[::2] = np.nan
        weights[1::2, ::2] = resistance[1::2, ::2] = np.nan
    elif case == 'shared':
        pbd.temperature[:, [1, 3, 4]] += 75
    elif case == 'fixed':
        cloth.fixed[:, 1] = pbd.fixed[:, 2] = True
        cloth.capacity[:, 1] = pbd.capacity[:, 2] = np.nan
    elif case == 'padding':
        valid[:, 2] = False
        fraction[:, 2] = np.nan
        cloth.valid[::2, 0] = pbd.valid[1::2, 3] = False
        position[::2, 0] = np.nan
        for side in (cloth, pbd):
            side.temperature[~side.valid] = side.capacity[~side.valid] = np.nan
    elif case == 'tail':
        fraction[::3, 1] = 0
        cloth.temperature[-1] = -7
        pbd.fixed[1::2, 0] = True
    elif case == 'equilibrium':
        weights[:] = [.25, .5, .25]
        cloth.temperature[:] = pbd.temperature[:] = 24
    elif case == 'disabled':
        valid[:] = False
        weights[:] = position[:] = fraction[:] = resistance[:] = np.nan
    elif case == 'reservoirs':
        cloth.fixed[:] = pbd.fixed[:] = True
        cloth.capacity[:] = pbd.capacity[:] = 0
    elif case == 'empty':
        return (.025, position, cloth, pbd, TOPOLOGY[:0], weights[:, :0], fraction[:, :0],
                resistance[:, :0], valid[:, :0])
    elif case == 'patch':
        position[:, :3] = [[1, 2, 3], [5, 2, 3], [1, 2, 5]]
        weights[:, 0] = [[.25, .25, .5], [.5, .5, 0]]
        cloth.temperature[:] = 14
        pbd.temperature[:] = 4
        fraction[:, 0] = .5
        resistance[:, 0] = 2
        return (.125, position, cloth, pbd, TOPOLOGY[:1], weights[:, :1], fraction[:, :1],
                resistance[:, :1], valid[:, :1])
    return .025, position, cloth, pbd, TOPOLOGY, weights, fraction, resistance, valid


def _compare(actual, expected, inputs):
    maximum = 0.

    def check(name, got, ref):
        nonlocal maximum
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        ratio = abs(got[finite].astype(float) - ref[finite]) / (LIMIT * (abs(ref[finite].astype(float)) + 1))
        worst = ratio.max(initial=0.)
        assert worst <= 1., (name, worst)
        maximum = max(maximum, worst)
        np.testing.assert_array_equal(got[ref == 0].view(np.uint32), ref[ref == 0].view(np.uint32))

    for name in ('area', 'contact_area', 'power'):
        check(name, getattr(actual, name), getattr(expected, name))
    for side, nodes in zip(('cloth', 'pbd'), inputs[2:4], strict=True):
        got, ref = getattr(actual, side), getattr(expected, side)
        for field in ref._fields:
            check(side + '.' + field, getattr(got, field), getattr(ref, field))
        still = nodes.fixed | (ref.nodal_power == 0)
        np.testing.assert_array_equal(got.temperature[still].view(np.uint32), ref.temperature[still].view(np.uint32))


def _run(level, program, inputs, folder):
    from neuron_sim.coupling.deformable.cloth_pbd_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def compiled(*args):
        helper = compile_support.namespace()
        directory = folder / str(launch.call_count)
        directory.mkdir(parents=True)
        neff, results = helper['compile_trn2'](program.function, *args, artifacts_dir=str(directory),
                                                simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return results

    with patch.object(kernel, 'build', return_value=program):
        if level == 'nki':
            with simulator_only():
                return kernel.cloth_pbd_heat(*inputs)
        with patch.object(program, 'simulate_batch', side_effect=compiled) as launch:
            result = kernel.cloth_pbd_heat(*inputs)
            assert launch.call_count == (len(inputs[1]) + 127) // 128
            return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case, nenv', [('stretch', 1), ('detached', 7), ('shared', 7), ('fixed', 7),
                                        ('padding', 7), ('frames', 7), ('tail', 129), ('equilibrium', 7),
                                        ('disabled', 1), ('reservoirs', 7), ('empty', 7), ('patch', 1)])
def test_exchange(level, case, nenv, tmp_path):
    from neuron_sim.coupling.deformable.cloth_pbd_heat import kernel

    inputs = _inputs(case, nenv)
    topology = inputs[4] if len(inputs[4]) else np.zeros((1, 2, 3), np.int32)
    program = kernel.build(bindings=topology, ncloth=4, npbd=5)
    reference = inputs
    for frame in range(3 if case == 'frames' else 1):
        if frame:
            inputs[1][:, 3, 2] += 1.25
            inputs[6][:, 1] = 0 if frame == 1 else .6
            inputs[2].fixed[:, 2] = frame == 1
            inputs[3].capacity[:, 1] *= 1.2
        expected = cloth_pbd_heat(*reference)
        actual = _run(level, program, inputs, tmp_path / str(frame))
        _compare(actual, expected, reference)
        if case == 'patch':
            np.testing.assert_array_equal(expected.power, [[10.]])
            np.testing.assert_array_equal(expected.cloth.nodal_power, [[-2.5, -2.5, -5., 0.]])
            np.testing.assert_array_equal(expected.pbd.nodal_power, [[5., 5., 0., 0., 0.]])
        if case == 'frames':
            def advance(state, result):
                return (*state[:2], state[2]._replace(temperature=result.cloth.temperature),
                        state[3]._replace(temperature=result.pbd.temperature), *state[4:])

            inputs = advance(inputs, actual)
            reference = advance(reference, expected)


@pytest.mark.simulator
def test_nki_reject_frozen_area(monkeypatch):
    from neuron_sim.coupling.deformable.cloth_pbd_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def frozen(cx, bindings):
        area = cx.binary('fill', cx.fields['fraction'], 1.)
        return area, cx.binary('mul', area, cx.fields['fraction'])

    inputs = _inputs('stretch', 1)
    monkeypatch.setattr(kernel, '_area', frozen)
    with simulator_only():
        actual = kernel.cloth_pbd_heat(*inputs)
    expected = cloth_pbd_heat(*inputs)
    with pytest.raises(AssertionError, match='area'):
        _compare(actual, expected, inputs)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def _nodes(temperature):
    return ThermalNodes(temperature, np.ones_like(temperature), np.zeros_like(temperature, bool),
                        np.ones_like(temperature, bool))


def _single(dtype):
    position = np.array([[[1, 2, 3], [5, 2, 3], [1, 2, 5]]], dtype)
    cloth = _nodes(np.array([[8, 12, 18]], dtype))
    pbd = _nodes(np.array([[2, 4, 6]], dtype))
    bindings = np.array([[[0, 1, 2], [2, 0, 1]]])
    weights = np.array([[[[.25, .25, .5], [.5, .5, 0]]]], dtype)
    return dict(timestep=.125, position=position, cloth=cloth, pbd=pbd, bindings=bindings, weights=weights,
                fraction=np.array([[.5]], dtype), resistance=np.array([[2]], dtype), valid=np.array([[True]]))


@pytest.mark.parametrize('stretch,share,resistance', [(1, .5, 2), (3, .5, 2), (-2, 1, 4), (.25, .125, 1)])
@pytest.mark.parametrize('reverse', [False, True])
def test_patch(dtype, stretch, share, resistance, reverse):
    data = _single(dtype)
    data['position'][0, 1, 0] = 1 + 4 * stretch
    data['fraction'][:] = share
    data['resistance'][:] = resistance
    if reverse:
        for key in ('cloth', 'pbd'):
            data[key].temperature[:] = 20 - data[key].temperature
    result = cloth_pbd_heat(**data)
    area = 4 * abs(stretch)
    power = (-10 if reverse else 10) * area * share / resistance
    np.testing.assert_array_equal(result.area, [[area]])
    np.testing.assert_array_equal(result.contact_area, [[area * share]])
    np.testing.assert_array_equal(result.power, [[power]])
    for key, factors in [('cloth', [-.25, -.25, -.5]), ('pbd', [.5, 0, .5])]:
        nodal = power * np.array([factors])
        step = getattr(result, key)
        np.testing.assert_array_equal(step.nodal_power, nodal)
        np.testing.assert_array_equal(step.temperature, data[key].temperature + nodal / 8)
        np.testing.assert_array_equal(step.fixed_power, 0)


@pytest.mark.parametrize('fixed_side', ['cloth', 'pbd', 'both', 'neither'])
def test_reservoir_balance(dtype, fixed_side):
    data = _single(dtype)
    for key in ('cloth', 'pbd'):
        nodes = data[key]
        nodes.capacity[:] = [1, 2, 4]
        if fixed_side in (key, 'both'):
            nodes.fixed[0, 2] = True
            nodes.capacity[0, 2] = 0
    with np.errstate(all='raise'):
        result = cloth_pbd_heat(**data)
    stored = supplied = 0
    for key, sign in [('cloth', 1), ('pbd', -1)]:
        step, nodes = getattr(result, key), data[key]
        np.testing.assert_array_equal(step.fixed_power, nodes.fixed * sign * 5)
        np.testing.assert_array_equal(step.temperature[nodes.fixed], nodes.temperature[nodes.fixed])
        stored += np.sum(nodes.capacity * (step.temperature - nodes.temperature))
        supplied += data['timestep'] * step.fixed_power.sum()
    assert stored == supplied


@pytest.mark.parametrize('mode', ['collapsed', 'detached', 'disabled', 'padded', 'equilibrium', 'empty'])
def test_no_exchange(dtype, mode):
    data = _single(dtype)
    if mode == 'collapsed':
        data['position'][0, 2] = [3, 2, 3]
    elif mode == 'detached':
        data['fraction'][:] = 0
    elif mode == 'disabled':
        data['valid'][:] = False
        data['fraction'][:] = np.nan
    elif mode == 'padded':
        data['pbd'].valid[0, 0] = False
        data['pbd'].temperature[0, 0] = np.nan
    elif mode == 'equilibrium':
        data['pbd'].temperature[:] = [12, 7, 16]
    else:
        data['bindings'] = data['bindings'][:0]
        for key in ('weights', 'resistance', 'fraction', 'valid'):
            data[key] = data[key][:, :0]
    if mode != 'equilibrium':
        data['weights'][:] = np.nan
        data['resistance'][:] = 0
    with np.errstate(all='raise'):
        result = cloth_pbd_heat(**data)
    assert result.power.shape == data['valid'].shape
    np.testing.assert_array_equal(result.power, 0)
    np.testing.assert_array_equal(result.area, 4 if mode in ('detached', 'equilibrium') else 0)
    np.testing.assert_array_equal(result.contact_area, 2 if mode == 'equilibrium' else 0)
    for key in ('cloth', 'pbd'):
        step = getattr(result, key)
        assert step.temperature.tobytes() == data[key].temperature.tobytes()
        np.testing.assert_array_equal(step.nodal_power, 0)
        np.testing.assert_array_equal(step.fixed_power, 0)


def _integrate(data):
    """Integrate constant point flux over each subarea using a signed dense basis."""
    cloth, pbd = data['cloth'], data['pbd']
    temperature, capacity, fixed = [np.concatenate(fields, axis=1) for fields in zip(cloth[:3], pbd[:3], strict=True)]
    initial = temperature.astype(float)
    basis = np.zeros((*data['valid'].shape, initial.shape[1]))
    area = np.zeros(data['valid'].shape)
    for row, (face, anchor) in enumerate(data['bindings']):
        points = data['position'][:, face].astype(float)
        edges = points[:, 1:] - points[:, :1]
        gram = edges @ edges.transpose(0, 2, 1)
        area[:, row] = np.sqrt(np.linalg.det(gram)) / 2
        basis[:, row, face] = data['weights'][:, row, 0]
        basis[:, row, anchor + cloth.temperature.shape[1]] = -data['weights'][:, row, 1]
    area[~data['valid']] = 0
    contact = area * data['fraction']
    terms = basis * initial[:, None, :] * (contact / data['resistance'])[..., None]
    power = terms.sum(axis=-1)
    loads = -basis * power[..., None]
    nodal = loads.sum(axis=1)
    reaction = np.where(fixed, -nodal, 0)
    final = initial + data['timestep'] * (nodal + reaction) / capacity
    return area, contact, power, abs(terms).sum(axis=-1), nodal, abs(loads).sum(axis=1), reaction, final


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('prescribed', [False, True])
def test_shared_edge_steps(dtype, nenv, prescribed):
    rng = np.random.default_rng(53)
    bindings = np.array([[[0, 1, 2], [4, 0, 2]], [[3, 2, 1], [2, 3, 4]], [[0, 1, 2], [1, 2, 0]]])
    shape = (nenv, len(bindings))
    weights = rng.dirichlet([2, 3, 4], size=(*shape, 2)).astype(dtype)
    weights[0, 1, 0] = [0, .25, .75]
    weights[0, 2, 1] = [0, 1, 0]
    fraction = np.broadcast_to(np.array([.25, .75, .5], dtype), shape).copy()
    valid = np.ones(shape, bool)
    valid[2::4, 1] = False
    resistance = rng.uniform(.8, 3, shape).astype(dtype)
    cloth = _nodes(rng.uniform(6, 10, (nenv, 4)).astype(dtype))
    pbd = _nodes(rng.uniform(1, 5, (nenv, 5)).astype(dtype))
    pbd.temperature[:, 3] = 22
    for nodes in (cloth, pbd):
        nodes.capacity[:] = rng.uniform(1, 4, nodes.capacity.shape)
        nodes.fixed[:, 2] = prescribed
    base = np.array([[0, 0, 0], [2, 0, 1], [0, 1, 1], [2, 2, 0]], dtype)
    initial = base * rng.uniform(.75, 1.25, (nenv, 1, 3)).astype(dtype)
    for stretch, share in [(1, .5), (1.75, 0), (.625, .25)]:
        position = initial.copy()
        position[:, :, 0] *= stretch
        fraction[::2, 2] = share
        data = dict(timestep=.0625, position=position, cloth=cloth, pbd=pbd, bindings=bindings, weights=weights,
                    fraction=fraction, resistance=resistance, valid=valid)
        area, contact, power, scale, nodal, total, reaction, final = _integrate(data)
        result = cloth_pbd_heat(**data)
        assert all(field.dtype == dtype for field in (*result[2:], *result.cloth, *result.pbd))
        _check(result.area, area)
        _check(result.contact_area, contact)
        _check(result.power, power, scale)
        np.testing.assert_array_equal(result.power[contact == 0], 0)
        for step, nodes, indices in [(result.cloth, cloth, slice(4)), (result.pbd, pbd, slice(4, None))]:
            _check(step.nodal_power, nodal[:, indices], total[:, indices])
            _check(step.fixed_power, reaction[:, indices], np.where(nodes.fixed, total[:, indices], 0))
            _check(step.temperature, final[:, indices])
            unchanged = nodes.fixed | (total[:, indices] == 0)
            assert step.temperature[unchanged].tobytes() == nodes.temperature[unchanged].tobytes()
            np.testing.assert_array_equal(step.fixed_power[~nodes.fixed], 0)
        balance = result.cloth.nodal_power.sum(axis=1) + result.pbd.nodal_power.sum(axis=1)
        _check(balance, np.zeros(nenv), abs(nodal).sum(axis=1))
        cloth = cloth._replace(temperature=result.cloth.temperature)
        pbd = pbd._replace(temperature=result.pbd.temperature)


@pytest.mark.parametrize('field', ['resistance', 'fraction', 'weights', 'bindings', 'capacity'])
def test_invalid_connection(dtype, field):
    data = _single(dtype)
    if field == 'capacity':
        data['cloth'].capacity[0, 0] = 0
    else:
        data[field].flat[0] = -1
    with pytest.raises(ValueError):
        cloth_pbd_heat(**data)
