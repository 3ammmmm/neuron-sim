"""Independent nodal energy equations for the three-terminal network.

Independent state replay in NKI and trn2 instruction simulation.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.rigid_cloth_cable_heat import reference as numpy_ref
from neuron_sim.coupling.deformable.rigid_cloth_cable_heat.reference import rigid_cloth_cable_heat
from tests.support import compiled

SIDES = ('rigid', 'cloth', 'cable')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def network(dtype, nenv=1):
    rng = np.random.default_rng(570)
    data = dict(
        bindings=np.array([[0, 0, 1, 2, 0, 1], [0, 2, 1, 3, 1, 2], [1, 0, 2, 3, 1, 0]]),
        weights=np.array([[.125, .375, .5], [.5, .25, .25], [.25, .625, .125]], dtype),
        coordinate=rng.uniform(0, 1, (nenv, 3)).astype(dtype),
        conductance=rng.uniform(.5, 4, (nenv, 3, 3)).astype(dtype),
        active=np.ones((nenv, 3, 3), bool), dt=rng.uniform(.1, .6, (nenv, 1)).astype(dtype),
    )
    for name, base in zip((*SIDES, 'junction'), ([12, 3], [1, 4, 2, 6], [9, 7, 3], [5, 8, 4]), strict=True):
        shape = nenv, len(base)
        data[name + '_temperature'] = (base + rng.uniform(-1, 1, shape)).astype(dtype)
        data[name + '_capacity'] = rng.uniform(1, 5, shape).astype(dtype)
        if name in SIDES:
            data[name + '_fixed'] = np.zeros(shape, bool)
    return data


def nodal_reference(data, env):
    names = (*SIDES, 'junction')
    old = np.concatenate([data[name + '_temperature'][env] for name in names]).astype(float)
    capacity = np.concatenate([data[name + '_capacity'][env] for name in names]).astype(float)
    fixed = np.concatenate([data[name + '_fixed'][env] for name in SIDES] + [np.zeros(len(data['bindings']), bool)])
    offsets = np.cumsum([0] + [data[name + '_temperature'].shape[1] for name in SIDES])
    matrix = np.diag(capacity)
    rhs = np.zeros_like(old)
    edges = []
    for joint, binding in enumerate(data['bindings']):
        fraction = float(data['coordinate'][env, joint])
        bases = ([1], data['weights'][joint], [1 - fraction, fraction])
        for side, basis in enumerate(bases):
            if not data['active'][env, joint, side]:
                continue
            factor = float(data['dt'][env, 0]) * float(data['conductance'][env, joint, side])
            direction = np.zeros_like(old)
            direction[offsets[-1] + joint] = 1
            start = (0, 1, 4)[side]
            for corner, weight in enumerate(basis):
                direction[offsets[side] + binding[start + corner]] -= weight
            matrix += factor * np.outer(direction, direction)
            rhs -= factor * (direction @ old) * direction
            edges.append((joint, side, direction, factor))
    free = ~fixed & (matrix.diagonal() > 0)
    delta = np.zeros_like(old)
    delta[free] = np.linalg.solve(matrix[np.ix_(free, free)], rhs[free])
    branch = np.zeros((len(data['bindings']), 3))
    heat = np.zeros_like(old)
    magnitude = np.zeros_like(old)
    for joint, side, direction, factor in edges:
        branch[joint, side] = factor * (direction @ old + direction @ delta)
        contribution = direction * branch[joint, side]
        heat -= contribution
        magnitude += abs(contribution)
    return old + delta, branch, heat, magnitude, np.where(fixed, -heat, 0)


def check(data):
    before = {key: value.copy() for key, value in data.items()}
    result = rigid_cloth_cable_heat(**data)
    for key, value in data.items():
        np.testing.assert_array_equal(value, before[key])
    dtype = data['rigid_temperature'].dtype
    nenv = len(data['rigid_temperature'])
    reference = [nodal_reference(data, env) for env in range(nenv)]
    temperature, branch, heat, magnitude, reaction = map(np.stack, zip(*reference, strict=True))
    ratios = []

    def compare(actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
        ratio = abs(actual.astype(float) - expected) / bound
        ratios.append(ratio.max(initial=0))
        assert np.all(ratio <= 1), (ratios[-1], np.unravel_index(ratio.argmax(), ratio.shape))

    compare(result.branch_heat, branch)
    np.testing.assert_array_equal(result.branch_heat[~data['active']], 0)
    offset = 0
    balance = np.zeros(nenv)
    scale = np.zeros(nenv)
    for name in (*SIDES, 'junction'):
        old = data[name + '_temperature']
        end = offset + old.shape[1]
        columns = slice(offset, end)
        if name == 'junction':
            new, incoming = result.junction_temperature, result.junction_heat
            isolated = ~np.any(data['active'] & (data['conductance'] > 0), axis=-1) | (data['dt'] == 0)
            np.testing.assert_array_equal(new[isolated], old[isolated])
        else:
            new, incoming, fixed_heat = getattr(result, name)
            fixed = data[name + '_fixed']
            np.testing.assert_array_equal(new[fixed].view('u' + str(dtype.itemsize)),
                                          old[fixed].view('u' + str(dtype.itemsize)))
            np.testing.assert_array_equal(fixed_heat[~fixed], 0)
            compare(fixed_heat, reaction[:, columns], magnitude[:, columns])
            balance -= fixed_heat.astype(float).sum(axis=1)
            scale += abs(reaction[:, columns]).sum(axis=1)
        compare(new, temperature[:, columns])
        compare(incoming, heat[:, columns], magnitude[:, columns])
        capacity = data[name + '_capacity'].astype(float)
        balance += (capacity * (new.astype(float) - old)).sum(axis=1)
        scale += (capacity * (abs(temperature[:, columns]) + abs(old))).sum(axis=1)
        offset = end
    ratios.append(np.max(abs(balance) / (16 * np.finfo(dtype).eps * (scale + 1))))
    assert ratios[-1] <= 1
    return result


@pytest.mark.parametrize('storage', [0, .25, 8])
def test_shared_junctions(dtype, storage):
    data = network(dtype)
    data['junction_capacity'].fill(storage)
    result = check(data)
    assert np.all(result.branch_heat != 0)


@pytest.mark.parametrize('disconnected', [0, 1, 2])
def test_two_terminal(dtype, disconnected):
    data = network(dtype)
    data['active'][..., disconnected] = False
    data['junction_capacity'].fill(0)
    result = check(data)
    side = SIDES[disconnected]
    np.testing.assert_array_equal(getattr(result, side).temperature, data[side + '_temperature'])
    np.testing.assert_array_equal(getattr(result, side).heat, 0)


def test_thermostats(dtype):
    data = network(dtype, 7)
    for name in SIDES:
        data[name + '_fixed'][:, 0] = True
        data[name + '_capacity'][:, 0] = 0
    data['coordinate'][0] = [0, 1, 0]
    data['weights'][1] = [0, 1, 0]
    result = check(data)
    for side in result[:3]:
        assert np.any(side.fixed_heat != 0)


def test_all_fixed_closed_form(dtype):
    data = network(dtype)
    for name, value in zip(SIDES, (12, 2, 7), strict=True):
        data[name + '_temperature'].fill(value)
        data[name + '_fixed'].fill(True)
    data['junction_temperature'].fill(3)
    data['junction_capacity'].fill(2)
    data['dt'].fill(.5)
    data['conductance'][:] = [4, 2, 2]
    data['coordinate'].fill(.25)
    result = check(data)
    np.testing.assert_array_equal(result.junction_temperature, 6.5)
    np.testing.assert_array_equal(result.branch_heat, [[[-11, 4.5, -.5]] * 3])


def test_isolation_and_zero_step(dtype):
    data = network(dtype, 7)
    data['active'][:, 0] = False
    data['bindings'][0] = -1
    data['weights'][0] = np.nan
    data['coordinate'][:, 0] = np.nan
    data['conductance'][:, 1] = 0
    data['junction_capacity'][:, :2] = 0
    data['dt'][0] = 0
    result = check(data)
    np.testing.assert_array_equal(result.branch_heat[0], 0)
    np.testing.assert_array_equal(result.branch_heat[:, :2], 0)
    for name in SIDES:
        np.testing.assert_array_equal(getattr(result, name).temperature[0], data[name + '_temperature'][0])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history_disconnect_reconnect(dtype, nenv):
    data = network(dtype, nenv)
    for frame in range(3):
        data['active'][:] = (np.arange(nenv * 9).reshape(nenv, 3, 3) + frame) % 4 != 0
        if frame == 1:
            data['active'][:, 1] = False
        result = check(data)
        for name in SIDES:
            data[name + '_temperature'] = getattr(result, name).temperature
        data['junction_temperature'] = result.junction_temperature


def test_not_sequential(dtype):
    data = network(dtype)
    joint = check(data)
    for index in range(3):
        data['active'][:] = False
        data['active'][:, index] = True
        sequential = check(data)
        for name in SIDES:
            data[name + '_temperature'] = getattr(sequential, name).temperature
        data['junction_temperature'] = sequential.junction_temperature
    assert abs(joint.rigid.temperature[0, 0] - sequential.rigid.temperature[0, 0]) > .01
    assert abs(joint.junction_temperature[0, 0] - sequential.junction_temperature[0, 0]) > .01


def test_single_junction(dtype):
    result = rigid_cloth_cable_heat(
        np.array([[12]], dtype), np.array([[1, 2, 3]], dtype), np.array([[5, 9]], dtype),
        np.array([[2.5]], dtype), [[0, 0, 1, 2, 0, 1]], [.25, .5, .25], .25, 2,
        1, [.25, .5, .25], [.75, .25], 1, .5,
    )
    np.testing.assert_array_equal(result.junction_temperature, [[5]])
    np.testing.assert_array_equal(result.branch_heat, [[[-3.5, 1.5, -.5]]])
    np.testing.assert_array_equal(result.cloth.temperature, [[2.5, 3.5, 4.5]])
    np.testing.assert_array_equal(result.cable.temperature, [[4.5, 8.5]])
    np.testing.assert_array_equal(result.rigid.temperature, [[8.5]])


def test_empty_network(dtype):
    data = network(dtype)
    for key in ('bindings', 'weights'):
        data[key] = data[key][:0]
    for key in ('junction_temperature', 'junction_capacity', 'active', 'conductance', 'coordinate'):
        data[key] = data[key][:, :0]
    result = check(data)
    for name in SIDES:
        np.testing.assert_array_equal(getattr(result, name).temperature, data[name + '_temperature'])


@pytest.mark.parametrize('key', ['rigid_capacity', 'junction_capacity', 'conductance', 'coordinate', 'weights', 'dt'])
def test_invalid_parameters(dtype, key):
    data = network(dtype)
    data[key].flat[0] = -1
    with pytest.raises(ValueError):
        rigid_cloth_cable_heat(**data)


CASES = [('shared', 7), ('instant', 7), ('fixed', 1), ('thermostats', 7), ('isolation', 7),
         ('history', 129), ('repeated', 7), ('single', 1), ('tail', 129),
         ('no_rigid', 7), ('no_cloth', 7), ('no_cable', 7)]


def _network(case, nenv):
    from neuron_sim.coupling.deformable.rigid_cloth_cable_heat import kernel as heat

    rng = np.random.default_rng(157)
    data = dict(bindings=np.array([[0, 0, 1, 2, 0, 1], [0, 2, 3, 1, 1, 2], [1, 3, 2, 0, 2, 1]]),
                weights=np.array([[.25, .25, .5], [.125, .625, .25], [.5, .375, .125]], np.float32),
                coordinate=rng.random((nenv, 3), dtype=np.float32),
                conductance=rng.uniform(.5, 4, (nenv, 3, 3)).astype(np.float32),
                active=np.ones((nenv, 3, 3), bool), dt=rng.uniform(.1, .6, (nenv, 1)).astype(np.float32))
    for name, base in zip(heat.STATES, ([12, 3], [1, 4, 2, 6], [9, 7, 3], [5, 8, 4]), strict=True):
        shape = nenv, len(base)
        data[name + '_temperature'] = (base + rng.uniform(-1, 1, shape)).astype(np.float32)
        data[name + '_capacity'] = rng.uniform(1, 5, shape).astype(np.float32)
        if name in heat.SIDES:
            data[name + '_fixed'] = np.zeros(shape, bool)
    if case.startswith('no_'):
        side = heat.SIDES.index(case[3:])
        data['active'][:, :, side] = False
        data['conductance'][:, :, side] = np.nan
        data['bindings'][:, (slice(0, 1), slice(1, 4), slice(4, 6))[side]] = -1
    elif case == 'instant':
        data['junction_capacity'].fill(0)
    elif case == 'fixed':
        for name, value in zip(heat.SIDES, (12, 2, 7), strict=True):
            data[name + '_fixed'].fill(True)
            data[name + '_temperature'].fill(value)
            data[name + '_capacity'].fill(0)
        data['junction_temperature'].fill(3)
        data['junction_capacity'].fill(2)
        data['conductance'][:] = [4, 2, 2]
        data['coordinate'].fill(.25)
        data['dt'].fill(.5)
    elif case == 'thermostats':
        for name in heat.SIDES:
            data[name + '_fixed'][:, 0] = True
            data[name + '_capacity'][:, 0] = 0
            data[name + '_temperature'][0, 0] = -0.
        data['coordinate'][0] = [0, 1, 0]
        data['weights'][1] = [0, 1, 0]
    elif case == 'isolation':
        data['junction_temperature'][:, 0] = -0.
        data['active'][:, 0] = False
        data['bindings'][0] = -1
        data['weights'][0] = np.nan
        data['coordinate'][:, 0] = np.nan
        data['conductance'][:, 1] = 0
        data['junction_capacity'][:, :2] = 0
        data['dt'][0] = 0
    elif case == 'repeated':
        data['bindings'][:, 2] = data['bindings'][:, 1]
        data['bindings'][:, 5] = data['bindings'][:, 4]
    elif case == 'single':
        for key in ('weights', 'bindings'):
            data[key] = data[key][:1]
        for key in ('junction_temperature', 'junction_capacity', 'conductance', 'coordinate', 'active'):
            data[key] = data[key][:, :1]
    elif case == 'tail':
        data['active'][:] = rng.random(data['active'].shape) > .3
        data['active'][-1] = True
        data['rigid_temperature'][-1] = [-5, 15]
    return data


def _fields(result):
    return (*(field for side in result[:3] for field in side), *result[3:])


def _check(actual, expected, data):
    from neuron_sim.coupling.deformable.rigid_cloth_cable_heat import kernel as heat

    peak = 0.
    for name, got, want in zip(heat.BINDING.writes, _fields(actual), _fields(expected), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all() and np.isfinite(want).all()
        reference = want.astype(np.float64)
        ratio = abs(got - reference) / (16 * np.finfo(np.float32).eps * (abs(reference) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, ratio[worst])
        if ratio[worst] >= peak:
            peak = ratio[worst]
    off = ~data['active'] | (data['conductance'] == 0) | (data['dt'][:, :, None] == 0)
    np.testing.assert_array_equal(actual.branch_heat[off].view('u4'), expected.branch_heat[off].view('u4'))
    isolated = off.all(axis=-1)
    np.testing.assert_array_equal(actual.junction_heat[isolated].view('u4'),
                                  expected.junction_heat[isolated].view('u4'))
    np.testing.assert_array_equal(actual.junction_temperature[isolated].view('u4'),
                                  data['junction_temperature'][isolated].view('u4'))
    for name, side, target in zip(heat.SIDES, actual[:3], expected[:3], strict=True):
        fixed = data[name + '_fixed']
        unchanged = fixed | (target.heat == 0)
        np.testing.assert_array_equal(side.temperature[unchanged].view('u4'),
                                      data[name + '_temperature'][unchanged].view('u4'))
        idle = target.heat == 0
        np.testing.assert_array_equal(side.heat[idle].view('u4'), target.heat[idle].view('u4'))
        np.testing.assert_array_equal(side.fixed_heat[~fixed].view('u4'), 0)
        np.testing.assert_array_equal(side.fixed_heat[fixed], -side.heat[fixed])


def _compiled(kernel, data, folder):
    from neuron_sim.coupling.deformable.rigid_cloth_cable_heat import kernel as heat

    compiler = compiled.fresh()
    batch = 0

    def launch(*args):
        nonlocal batch
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        batch += 1
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        stats = compiler.instruction_counts(artifacts)
        assert Path(neff).stat().st_size > 0 and stats['TENSOR_TENSOR'] > 0
        return outputs

    packed = heat._pack(kernel, [data[name] for name in kernel.reads], len(data['dt']))
    result = heat._launch(kernel, packed, launch)
    assert batch == (packed.nenv + 127) // 128
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), CASES)
def test_exchange(level, case, nenv, tmp_path):
    import nki

    from neuron_sim.coupling.deformable.rigid_cloth_cable_heat import kernel as heat

    data = _network(case, nenv)
    reference = data.copy()
    kernel = heat.build(sizes=tuple(data[name + '_temperature'].shape[1] for name in heat.STATES))
    assert 0 < kernel.sbuf_peak <= 212984
    for frame in range(3 if case == 'history' else 1):
        if case == 'history':
            data['active'][:] = (np.arange(nenv * 9).reshape(nenv, 3, 3) + frame) % 4 != 0
            if frame == 1:
                data['active'][:, 1] = False
            data['bindings'][:, 0] = np.roll([0, 0, 1], frame)
            data['coordinate'][:] = 1 - data['coordinate']
        expected = numpy_ref.rigid_cloth_cable_heat(**reference)
        with patch.object(numpy_ref, 'rigid_cloth_cable_heat', side_effect=AssertionError):
            if level == 'nki':
                with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                    actual = heat.run(**data)
                assert simulate.call_count == (nenv + 127) // 128
            else:
                actual = _compiled(kernel, data, tmp_path / str(frame))
        _check(actual, expected, data)
        if case == 'fixed':
            np.testing.assert_array_equal(actual.junction_temperature, 6.5)
            np.testing.assert_array_equal(actual.branch_heat, [[[-11, 4.5, -.5]] * 3])
        for inputs, result in ((data, actual), (reference, expected)):
            for name, side in zip(heat.SIDES, result[:3], strict=True):
                inputs[name + '_temperature'] = side.temperature
            inputs['junction_temperature'] = result.junction_temperature


@pytest.mark.simulator
@pytest.mark.parametrize('missing', range(3))
def test_nki_missing_branch(monkeypatch, missing):
    from neuron_sim.coupling.deformable.rigid_cloth_cable_heat import kernel as heat

    data = _network('shared', 7)
    expected = numpy_ref.rigid_cloth_cable_heat(**data)
    response = heat._response
    sides = iter(range(3))

    def omit(cx, basis, inverse, transfer):
        if next(sides) == missing:
            transfer = cx.binary('fill', transfer, 0.)
        return response(cx, basis, inverse, transfer)

    monkeypatch.setattr(heat, '_response', omit)
    actual = heat.run(**data)
    with pytest.raises(AssertionError, match='temperature|heat'):
        _check(actual, expected, data)
