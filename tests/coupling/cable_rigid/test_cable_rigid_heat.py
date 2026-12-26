"""Closed-form balances for cable end and body thermal contacts.

Compare every exchange port on NKI and compiled trn2 batches.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.cable_rigid.cable_rigid_heat import reference as cable_rigid_heat
from neuron_sim.coupling.cable_rigid.cable_rigid_heat import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(error / bound)
    assert ratio <= 1


def pair(dtype):
    return dict(node_temperature=np.array([[10]], dtype), body_temperature=np.array([[40]], dtype),
                node_capacity=2, body_capacity=4, joints=[[0, 0]], contact_length=3, resistance=2, dt=0.5)


@pytest.mark.parametrize('step', [2**-26, 0.5, 128])
def test_single(dtype, step):
    data = pair(dtype)
    data['dt'] = step
    result = cable_rigid_heat.run(**data)
    heat = -40 * np.expm1(-1.125 * step)
    for value in result:
        assert value.dtype == dtype
    reference_check(result.node_temperature, [[10 + heat / 2]])
    reference_check(result.body_temperature, [[40 - heat / 4]])
    reference_check(result.heat_rate, [[heat / step]])
    reference_check(result.node_heat, [[heat]])
    np.testing.assert_array_equal(result.body_heat, -result.node_heat)
    np.testing.assert_array_equal(result.external_heat, [0])
    np.testing.assert_array_equal(data['node_temperature'], [[10]])
    np.testing.assert_array_equal(data['body_temperature'], [[40]])


def test_parallel(dtype):
    data = pair(dtype)
    data.update(joints=[[0, 0], [0, 0], [0, 0]], contact_length=[1, 2, 3], resistance=[2, 2, 1])
    result = cable_rigid_heat.run(**data)
    heat = 40 * (1 - np.exp(-1.6875))
    reference_check(result.heat_rate, heat * np.array([[2, 4, 12]]) / 9)
    reference_check(result.node_temperature, 10 + heat / 2)
    reference_check(result.body_temperature, 40 - heat / 4)


def test_shared_network(dtype):
    result = cable_rigid_heat.run(np.array([[0, 80]], dtype), np.array([[20, 60]], dtype),
                                  [2, 1], [2, 1], [[0, 0], [0, 1], [1, 0]], 1, 1, 100)
    reference_check(result.heat_rate, [[0.1, 0.3, -0.3]])
    reference_check(result.node_heat, [[40, -30]])
    reference_check(result.body_heat, [[20, -30]])
    reference_check(result.node_temperature, [[20, 50]])
    reference_check(result.body_temperature, [[30, 30]])
    np.testing.assert_array_equal(result.external_heat, [0])


def test_unequal_branches(dtype):
    result = cable_rigid_heat.run(np.array([[50]], dtype), np.array([[10, 90]], dtype),
                                  4, [2, 3], [[0, 0], [0, 1]], [1, 3], 1, 0.5)
    loss = 40 * (1 - math.exp(-0.75)) / 1.5
    gain = 60 * (1 - math.exp(-1))
    reference_check(result.heat_rate, [[-2 * loss, 2 * gain]])
    reference_check(result.node_heat, gain - loss, gain + loss)
    reference_check(result.body_heat, [[loss, -gain]])
    reference_check(result.node_temperature, 50 + (gain - loss) / 4)
    reference_check(result.body_temperature, [[10 + loss / 2, 90 - gain / 3]])


@pytest.mark.parametrize('side', ['node', 'body'])
def test_shared_reservoir(dtype, side):
    cold = np.array([[0, 20]], dtype)
    hot = np.array([[100]], dtype)
    if side == 'body':
        result = cable_rigid_heat.run(cold, hot, 2, 0, [[0, 0], [1, 0]], [1, 2], 1, 1, body_fixed=True)
        fixed, free, sign = result.body_temperature, result.node_temperature, 1
    else:
        result = cable_rigid_heat.run(hot, cold, 0, 2, [[0, 0], [0, 1]], [1, 2], 1, 1, node_fixed=True)
        fixed, free, sign = result.node_temperature, result.body_temperature, -1
    heat = np.array([[200 * (1 - np.exp(-0.5)), 160 * (1 - np.exp(-1))]])
    np.testing.assert_array_equal(fixed, [[100]])
    reference_check(free, [[heat[0, 0] / 2, 20 + heat[0, 1] / 2]])
    reference_check(result.heat_rate, sign * heat)
    reference_check(result.external_heat, heat.sum())


def test_two_thermostats(dtype):
    result = cable_rigid_heat.run(**pair(dtype), node_fixed=True, body_fixed=True)
    np.testing.assert_array_equal(result.heat_rate, [[45]])
    np.testing.assert_array_equal(result.node_heat, [[22.5]])
    np.testing.assert_array_equal(result.body_heat, [[-22.5]])
    np.testing.assert_array_equal(result.external_heat, [0])
    np.testing.assert_array_equal(result.node_temperature, [[10]])
    np.testing.assert_array_equal(result.body_temperature, [[40]])


@pytest.mark.parametrize('change', [dict(active=False, joints=[[-1, 99]], resistance=np.nan),
                                    dict(contact_length=0), dict(dt=0), dict(joints=np.empty((0, 2), int)),
                                    dict(body_temperature=None)])
def test_no_response(dtype, change):
    data = pair(dtype) | change
    if data['body_temperature'] is None:
        data['body_temperature'] = data['node_temperature'].copy()
    result = cable_rigid_heat.run(**data)
    for actual, key in zip(result[:2], ['node_temperature', 'body_temperature'], strict=True):
        assert actual.tobytes() == data[key].tobytes()
    for value in result[2:]:
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize('switch', [False, True])
def test_reference_two_steps(dtype, switch):
    data = pair(dtype)
    data.update(body_temperature=np.array([[40, 0]], dtype), joints=[[0, 0], [0, 1]])
    first = cable_rigid_heat.run(**data, active=[True, False])
    data.update(node_temperature=first.node_temperature, body_temperature=first.body_temperature)
    second = cable_rigid_heat.run(**data, active=[not switch, switch])
    fraction = 1 - np.exp(-0.5625)
    initial = 40 * fraction
    if switch:
        transfer = -(10 + initial / 2) * 4 / 3 * fraction
        reference_check(second.body_temperature, [[40 - initial / 4, -transfer / 4]])
        reference_check(second.heat_rate, [[0, 2 * transfer]])
        reference_check(second.node_temperature, 10 + (initial + transfer) / 2)
    else:
        total = 40 * (1 - np.exp(-1.125))
        reference_check(second.node_temperature, 10 + total / 2)
        reference_check(second.body_temperature, [[40 - total / 4, 0]])
        reference_check(second.heat_rate, [[2 * (total - initial), 0]])


def test_mixed_batch(dtype):
    env = np.arange(129)
    nodes = np.stack((env, -env, env + 10), axis=1).astype(dtype)
    bodies = np.stack((200 - env, env - 40), axis=1).astype(dtype)
    node, body = 2 * (env % 2), (env // 2) % 2
    joints = np.stack((node, body), axis=1)[:, None, :]
    fixed_node, fixed_body = env % 3 == 0, env % 5 == 0
    active = env % 7 != 0
    step = (env + 1) / 128
    result = cable_rigid_heat.run(nodes, bodies, 2, 4, joints, 1, 2, step, active=active[:, None],
                                  node_fixed=fixed_node[:, None], body_fixed=fixed_body[:, None],
                                  edges=[[0, 1], [1, 2]])
    expected_nodes, expected_bodies = nodes.astype(float), bodies.astype(float)
    energy = np.zeros(129)
    for row in env[active]:
        cold, hot = node[row], body[row]
        gap = expected_bodies[row, hot] - expected_nodes[row, cold]
        inverse = (0 if fixed_node[row] else 0.5) + (0 if fixed_body[row] else 0.25)
        duration = step[row] / 2
        energy[row] = gap * (-math.expm1(-duration * inverse) / inverse if inverse else duration)
        if not fixed_node[row]:
            expected_nodes[row, cold] += energy[row] / 2
        if not fixed_body[row]:
            expected_bodies[row, hot] -= energy[row] / 4
    reference_check(result.node_temperature, expected_nodes)
    reference_check(result.body_temperature, expected_bodies)
    reference_check(result.heat_rate, (energy / step)[:, None])
    reference_check(result.external_heat, energy * (fixed_body.astype(int) - fixed_node.astype(int)))
    np.testing.assert_array_equal(result.node_temperature[fixed_node], nodes[fixed_node])
    np.testing.assert_array_equal(result.body_temperature[fixed_body], bodies[fixed_body])
    np.testing.assert_array_equal(result.node_heat.sum(1), -result.body_heat.sum(1))
    change = 2 * (result.node_temperature - nodes).sum(1) + 4 * (result.body_temperature - bodies).sum(1)
    scale = 2 * (abs(expected_nodes) + abs(nodes)).sum(1) + 4 * (abs(expected_bodies) + abs(bodies)).sum(1)
    reference_check(change, energy * (fixed_body.astype(int) - fixed_node.astype(int)), scale)


@pytest.mark.parametrize('change', [dict(resistance=0), dict(contact_length=-1), dict(node_capacity=0),
                                    dict(dt=-1), dict(joints=[[0, -1]]), dict(joints=[[1, 0]])])
def test_invalid(change):
    with pytest.raises(ValueError):
        cable_rigid_heat.run(**(pair(np.float64) | change))


def test_interior_node(dtype):
    data = pair(dtype)
    data.update(node_temperature=np.zeros((1, 3), dtype), joints=[[1, 0]], edges=[[0, 1], [1, 2]])
    with pytest.raises(ValueError, match='ends'):
        cable_rigid_heat.run(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.coupling.cable_rigid.cable_rigid_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        def simulate(model, data):
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, heat.BINDING.segment)
            assert info['executed'] == 'simulator'
            return result
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.namespace()

    def compiled(model, data):
        kernel = heat.build(model)

        def batch(*ports):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler['compile_trn2'](kernel.function, *ports, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            for name, value in zip(kernel.output_names, outputs, strict=True):
                assert value.dtype == np.float32
                assert value.shape == (128, 1, getattr(data, name).size // data.nenv, 1)
            return outputs

        with patch.object(kernel, 'simulate_batch', new=batch):
            return kernel.simulate(data)
    return compiled


def network(**changes):
    return dict(node_temperature=np.array([[10, -0., 70]], np.float32),
                body_temperature=np.array([[40, 5]], np.float32), node_capacity=[2, 1, 3], body_capacity=[4, 2],
                joints=[[0, 0], [0, 1], [2, 0]], contact_length=[3, 1, 2], resistance=[2, 3, 4], dt=0.5,
                edges=[[0, 1], [1, 2]]) | changes


def kernel_check(execute, inputs, *, model=None, reference=None):
    from neuron_sim.coupling.cable_rigid.cable_rigid_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    expected = numpy_ref.run(**(inputs if reference is None else reference))
    spec, data = heat.bind(**inputs)
    if model is None:
        model = spec
    assert model == spec
    assert 0 < heat.build(model).sbuf_peak <= _conv.CAPACITY
    before = [getattr(data, name).tobytes() for name in heat.BINDING.reads]
    result = execute(model, data)
    assert before == [getattr(data, name).tobytes() for name in heat.BINDING.reads]
    env, slot = np.nonzero(data.active)
    energy = abs(expected.heat_rate[env, slot] * data.dt[env]).astype(float)
    scales = {}
    supply = np.zeros(data.nenv)
    for column, side in enumerate(('node', 'body')):
        name = side + '_temperature'
        initial = getattr(data, name)
        fixed = getattr(data, side + '_fixed')
        scale = np.zeros(initial.shape)
        np.add.at(scale, (env, data.joints[env, slot, column]), energy)
        scales[side + '_heat'] = scale
        supply += np.where(fixed, abs(getattr(expected, side + '_heat')), 0.).sum(axis=1, dtype=float)
        held = fixed | (scale == 0)
        assert getattr(result, name)[held].tobytes() == initial[held].tobytes()
        silent = scale == 0
        assert getattr(result, side + '_heat')[silent].tobytes() == getattr(expected, side + '_heat')[silent].tobytes()
    scales['external_heat'] = supply
    silent = expected.heat_rate == 0
    assert result.heat_rate[silent].tobytes() == expected.heat_rate[silent].tobytes()
    idle = silent.all(axis=1)
    assert result.external_heat[idle].tobytes() == expected.external_heat[idle].tobytes()
    for name, target in zip(expected._fields, expected, strict=True):
        actual = getattr(result, name)
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        error = abs(actual - target.astype(float))
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + scales.get(name, abs(target.astype(float))))
        ratio = (error / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio)
    return result, expected


@pytest.mark.parametrize('changes', [
    dict(joints=[[0, 0]] * 3, dt=120.),
    dict(dt=2.**-26),
    dict(node_fixed=[True, False, False], node_capacity=[0, 1, 3], body_fixed=[False, True], body_capacity=[4, 0]),
    dict(node_fixed=True, body_fixed=True, node_capacity=0, body_capacity=0),
    dict(joints=[[0, 1], [-1, 99], [2, 0]], active=[True, False, True], resistance=[2, np.nan, 3],
         contact_length=[1, np.inf, 0]),
    dict(dt=0.),
    dict(joints=np.empty((0, 2), int), contact_length=1, resistance=2),
], ids=['parallel', 'tiny', 'fixed', 'reservoirs', 'padding', 'zero_step', 'empty'])
def test_exchange(execute, changes):
    kernel_check(execute, network(**changes))


def test_isolated(execute):
    inputs = dict(node_temperature=np.array([[10], [40]], np.float32),
                  body_temperature=np.array([[40], [40]], np.float32), node_capacity=2, body_capacity=4,
                  joints=[[0, 0]], contact_length=3, resistance=2, dt=0.5)
    result, _ = kernel_check(execute, inputs)
    np.testing.assert_array_equal(result.node_heat, -result.body_heat)
    assert result.heat_rate[0, 0] > 0 and result.heat_rate[1, 0] == 0


def test_no_bodies(execute):
    kernel_check(execute, network(body_temperature=np.empty((1, 0), np.float32), body_capacity=1, active=False))


@pytest.mark.simulator
@pytest.mark.compiled
def test_swap(execute):
    from neuron_sim.coupling.cable_rigid.cable_rigid_heat import kernel as heat

    inputs = network(active=[True, False, False])
    model, _ = heat.bind(**inputs)
    original, _ = kernel_check(execute, inputs, model=model)
    swapped, _ = kernel_check(execute, inputs | dict(joints=[[0, 1], [0, 0], [2, 1]]), model=model)
    assert original.body_heat[0, 0] < 0 and original.body_heat[0, 1] == 0
    assert swapped.body_heat[0, 0] == 0 and swapped.body_heat[0, 1] > 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_two_steps(execute):
    from neuron_sim.coupling.cable_rigid.cable_rigid_heat import kernel as heat

    inputs = network()
    model, _ = heat.bind(**inputs)
    first, reference = kernel_check(execute, inputs, model=model)

    def advance(state):
        return inputs | dict(node_temperature=state.node_temperature, body_temperature=state.body_temperature,
                             active=[False, True, True], joints=[[0, 0], [2, 1], [0, 0]])

    kernel_check(execute, advance(first), model=model, reference=advance(reference))


@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed(execute, nenv):
    rng = np.random.default_rng(137)
    shape = (nenv, 3)
    joints = rng.integers(0, 2, (*shape, 2), dtype=np.int32)
    joints[..., 0] *= 2
    active = rng.random(shape) > 0.25
    active[0] = False
    active[-1] = True
    joints[-1] = [[2, 0], [2, 1], [0, 1]]
    inputs = network(node_temperature=rng.uniform(5, 30, shape).astype('f'),
                     body_temperature=rng.uniform(40, 110, (nenv, 2)).astype('f'),
                     node_capacity=rng.uniform(0.1, 10, shape), body_capacity=rng.uniform(1, 5, (nenv, 2)),
                     node_fixed=rng.random(shape) < 0.2, body_fixed=rng.random((nenv, 2)) < 0.3,
                     active=active, joints=joints, dt=np.geomspace(1e-7, 10, nenv),
                     contact_length=rng.uniform(0, 4, shape), resistance=rng.uniform(0.2, 3, shape))
    result, _ = kernel_check(execute, inputs)
    assert np.all(result.heat_rate[-1] > 0)
