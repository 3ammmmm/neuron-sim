"""Closed-form balances for cloth/rigid thermal attachments.

Independent energy balances for thermostatted cloth attachments.
Dynamic cloth thermostat exchange on NKI and the compiled trn2 program.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.coupling.cloth_rigid.cloth_rigid_heat.reference import (
    ClothRigidHeat,
    cloth_rigid_heat,
    cloth_rigid_heat_fixed,
)
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_patch(dtype):
    return np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0], [3, 2, 0]]], dtype=dtype)


def exact(result, *expected):
    for actual, values in zip(result, expected, strict=True):
        assert actual.dtype == result.temperature.dtype
        np.testing.assert_array_equal(actual, [values])


@pytest.mark.parametrize('body, weight, resistance, dt, heat', [
    (36, 1, 2, 0.5, 18), (-12, 1, 2, 0.5, -18), (36, 0.25, 2, 0.5, 4.5),
    (36, 1, 4, 0.5, 9), (12, 1, 2, 0.5, 0), (36, 0, 2, 0.5, 0), (36, 1, 2, 0, 0),
])
def test_uniform(dtype, body, weight, resistance, dt, heat):
    result = cloth_rigid_heat(reference_patch(dtype), np.full((1, 4), 12, dtype), [1, 2, 4, 8],
                              np.array([[body]], dtype), 8, [[0, 1, 2, 0]], weight, resistance, dt)
    assert result.temperature.dtype == dtype
    share = heat / 3
    exact(result, [heat], [share, share, share, 0], [-heat],
          [12 + share, 12 + share / 2, 12 + share / 4, 12], [body - heat / 8])


@pytest.mark.parametrize('height, heat', [(4, 36), (-2, 18), (0, 0)])
def test_current_area(dtype, height, heat):
    position = reference_patch(dtype)
    position[0, 2] = [1, 0, height]
    result = cloth_rigid_heat(position, np.zeros((1, 4), dtype), 1, np.array([[6]], dtype), 6,
                              [[2, 1, 0, 0]], 1, 1, 1)
    gains = [heat / 3] * 3 + [0]
    exact(result, [heat], gains, [-heat], gains, [6 - heat / 6])


def test_shared_edge_and_body(dtype):
    result = cloth_rigid_heat(reference_patch(dtype), np.array([[6, 12, 18, 24]], dtype), [1, 3, 5, 2],
                              np.array([[30]], dtype), 9, [[0, 1, 2, 0], [3, 2, 1, 0]], 1, 2, 1)
    exact(result, [27, 18], [9, 15, 15, 6], [-45], [15, 17, 21, 27], [25])


def test_reference_two_sides(dtype):
    result = cloth_rigid_heat(reference_patch(dtype), np.array([[6, 12, 18, 24]], dtype), 2,
                              np.array([[30, 0]], dtype), [9, 3], [[0, 1, 2, 0], [2, 1, 0, 1]],
                              [1, 0.5], [2, 1], 1)
    exact(result, [27, -18], [3, 3, 3, 0], [-27, 18], [7.5, 13.5, 19.5, 24], [27, 6])


def test_release(dtype):
    temperature = np.zeros((1, 4), dtype)
    bodies = np.array([[24, 12]], dtype)
    for mask, heat, cloth, rigid in [
        ([True, True], [36, 18], 9, [18, 6]),
        ([True, False], [13.5, 0], 11.25, [15.75, 6]),
        ([False, False], [0, 0], 11.25, [15.75, 6]),
        ([False, False], [0, 0], 11.25, [15.75, 6]),
    ]:
        result = cloth_rigid_heat(reference_patch(dtype), temperature, 2, bodies, [6, 3],
                                  [[0, 1, 2, 0], [0, 1, 2, 1]], 1, 2, 1, active=mask)
        exact(result, heat, [sum(heat) / 3] * 3 + [0], np.negative(heat), [cloth] * 3 + [0], rigid)
        temperature, bodies = result.temperature, result.body_temperature


@pytest.mark.parametrize('count', [0, 2])
def test_empty_or_padded(dtype, count):
    temperature = np.array([[-0., 1, 2, 3]], dtype)
    bodies = np.array([[-0.]], dtype)
    result = cloth_rigid_heat(reference_patch(dtype), temperature, 1, bodies, 1, np.full((count, 4), -1),
                              np.nan, 0, 1, active=False)
    exact(result, [0] * count, [0] * 4, [0], temperature[0], bodies[0])
    assert result.temperature.tobytes() == temperature.tobytes()
    assert result.body_temperature.tobytes() == bodies.tobytes()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch_balance(dtype, nenv):
    rng = np.random.default_rng(360)
    position = np.repeat(reference_patch(dtype), nenv, axis=0)
    position[:, :, 2] = rng.uniform(-1, 1, (nenv, 4))
    temperature = rng.uniform(2, 8, (nenv, 4)).astype(dtype)
    bodies = rng.uniform(0, 12, (nenv, 3)).astype(dtype)
    capacity = rng.uniform(2, 5, temperature.shape).astype(dtype)
    body_capacity = rng.uniform(3, 7, bodies.shape).astype(dtype)
    bindings = np.array([[0, 1, 2, 1], [1, 3, 2, 1], [2, 1, 0, 0], [3, 2, 1, 2]])
    weight = rng.uniform(0, 1, (nenv, 4)).astype(dtype)
    resistance = rng.uniform(1, 3, weight.shape).astype(dtype)
    dt = rng.uniform(0.05, 0.2, nenv).astype(dtype)
    active = rng.random(weight.shape) > 0.25
    active[0] = True
    for array in (position, temperature, bodies, capacity, body_capacity, bindings, weight, resistance, dt, active):
        array.flags.writeable = False
    result = cloth_rigid_heat(position, temperature, capacity, bodies, body_capacity,
                              bindings, weight, resistance, dt, active=active)

    old = np.concatenate((temperature, bodies), axis=1).astype(float)
    capacities = np.concatenate((capacity, body_capacity), axis=1).astype(float)
    incidence = np.zeros((4, 7))
    for row, binding in enumerate(bindings):
        incidence[row, binding[:3]] = 1 / 3
        incidence[row, 4 + binding[3]] = -1
    expected = np.zeros(weight.shape)
    for env, row in zip(*np.nonzero(active), strict=True):
        triangle = position[env, bindings[row, :3]].astype(float)
        edges = triangle[1:] - triangle[0]
        area = np.sqrt(np.linalg.det(edges @ edges.T)) / 2
        conductance = area * weight[env, row] / resistance[env, row]
        expected[env, row] = -conductance * dt[env] * (incidence[row] @ old[env])
    gains = expected @ incidence
    updated = old + gains / capacities
    ratios = []

    def check(actual, reference, scale=None):
        if scale is None:
            scale = abs(reference)
        error = abs(actual.astype(float) - reference)
        ratio = error / (16 * np.finfo(dtype).eps * (1 + scale))
        assert np.max(ratio) <= 1
        ratios.append(np.max(ratio))

    for field in result:
        assert field.dtype == dtype
    check(result.binding_heat, expected)
    np.testing.assert_array_equal(result.binding_heat[~active], 0)
    actual_gain = np.concatenate((result.node_heat, result.body_heat), axis=1)
    actual = np.concatenate((result.temperature, result.body_temperature), axis=1)
    check(actual_gain, gains, abs(expected) @ abs(incidence))
    check(actual, updated)
    check(actual_gain.astype(float).sum(axis=1), np.zeros(nenv), abs(gains).sum(axis=1))
    energy_change = ((actual.astype(float) - old) * capacities).sum(axis=1)
    check(energy_change, np.zeros(nenv), ((abs(old) + abs(updated)) * capacities).sum(axis=1))


@pytest.mark.parametrize('gap, masks, cloth, body, node_supply, body_supply', [
    (6, {'body_fixed': False}, [2, 2, 2], 0, [0, 0, 0], 0),
    (6, {'body_fixed': True}, [2, 2, 2], 6, [0, 0, 0], 6),
    (-6, {'body_fixed': True}, [-2, -2, -2], -6, [0, 0, 0], -6),
    (6, {'node_fixed': True, 'body_fixed': True}, [0, 0, 0], 6, [-2, -2, -2], 6),
    (6, {'node_fixed': [True, False, True]}, [0, 2, 0], 0, [-2, 0, -2], 0),
])
def test_fixed_triangle(dtype, gap, masks, cloth, body, node_supply, body_supply):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0]]], dtype)
    inputs = (position, np.zeros((1, 3), dtype), 1, np.array([[gap]], dtype), 1, [[0, 1, 2, 0]], 1, 1, 1)
    share = [gap / 3] * 3
    exact(cloth_rigid_heat(*inputs), [gap], share, [-gap], share, [0])
    exact(cloth_rigid_heat(*inputs, **masks), [gap], share, [-gap], cloth, [body], node_supply, [body_supply])


def test_fixed_shared_release(dtype):
    cloth = np.array([[6, 12, 18, 24]], dtype)
    bodies = np.array([[30, 0]], dtype)
    bindings = [[0, 1, 2, 0], [3, 2, 1, 0], [2, 1, 0, 1]]
    result = cloth_rigid_heat(reference_patch(dtype), cloth, [1, 3, 5, 2], bodies, [9, 3], bindings, 1, 2, 1,
                              node_fixed=[False, True, True, False], body_fixed=[True, False])
    exact(result, [27, 18, -18], [3, 9, 9, 6], [-45, 18], [9, 12, 18, 27], [30, 6], [0, -9, -9, 0], [45, 0])
    released = cloth_rigid_heat(reference_patch(dtype), result.temperature, [1, 3, 5, 2], result.body_temperature,
                                [9, 3], bindings, 1, 2, 1, active=False, node_fixed=True, body_fixed=True)
    exact(released, [0] * 3, [0] * 4, [0, 0], [9, 12, 18, 27], [30, 6], [0] * 4, [0, 0])


@pytest.mark.parametrize('side', ['node', 'body'])
def test_held_capacity_and_mask(dtype, side):
    inputs = dict(position=reference_patch(dtype), temperature=np.zeros((1, 4), dtype), capacity=1,
                  body_temperature=np.array([[6]], dtype), body_capacity=1, bindings=[[0, 1, 2, 0]],
                  weight=1, resistance=1, dt=1)
    with pytest.raises(TypeError):
        cloth_rigid_heat(**inputs, **{side + '_fixed': 1})
    for invalid in (0, -1, np.nan, np.inf):
        inputs['capacity' if side == 'node' else 'body_capacity'] = invalid
        with pytest.raises(ValueError):
            cloth_rigid_heat(**inputs, node_fixed=True, body_fixed=True)


@pytest.mark.parametrize('scan', ['gap', 'area'])
def test_fixed_rotated_ledger(dtype, scan):
    count = 129
    rng = np.random.default_rng(580)
    samples = rng.normal(size=(count, 4))
    quats = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    scalar, vector = quats[:, None, :1], quats[:, None, 1:]
    triangle = np.zeros((count, 3, 3))
    triangle[:, 1, 0] = 2
    triangle[:, 2, 1] = np.linspace(0, 4, count) if scan == 'area' else 1
    position = (triangle + 2 * np.cross(vector, np.cross(vector, triangle) + scalar * triangle)).astype(dtype)
    cloth = np.zeros((count, 3), dtype)
    cloth[:, 0] = -0.0
    bodies = np.full((count, 1), 6, dtype)
    if scan == 'gap':
        bodies[:, 0] = np.linspace(-12, 12, count)
    active = (np.arange(count) % 7 != 1)[:, None]
    fixed = rng.random((count, 4)) < 0.5
    capacity = np.array([1, 2, 4, 8], dtype)
    for array in (cloth, bodies, fixed, active):
        array.flags.writeable = False
    result = cloth_rigid_heat(position, cloth, capacity[:3], bodies, capacity[3], [[0, 1, 2, 0]], 0.5, 2, 0.5,
                              active=active, node_fixed=fixed[:, :3], body_fixed=fixed[:, 3:])

    edges = position[:, 1:].astype(float)
    area = np.sqrt(np.linalg.det(edges @ edges.swapaxes(1, 2)))[:, None] / 2
    transfer = active * area * bodies / 8
    gains = transfer * np.array([1 / 3, 1 / 3, 1 / 3, -1])
    supply = np.where(fixed, -gains, 0)
    initial = np.hstack((cloth, bodies)).astype(float)
    expected = initial + (gains + supply) / capacity
    updated = np.hstack((result.temperature, result.body_temperature))
    external = np.hstack((result.node_fixed_heat, result.body_fixed_heat))
    unchanged = fixed | (transfer == 0)
    assert updated[unchanged].tobytes() == initial.astype(dtype)[unchanged].tobytes()
    np.testing.assert_array_equal(external[~fixed], 0)
    np.testing.assert_array_equal(result.binding_heat[~active], 0)
    assert all(field.dtype == dtype for field in result)
    ratios = []

    def check(actual, reference, scale=None):
        assert actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if scale is None else scale))
        ratios.append(np.max(abs(actual.astype(float) - reference) / bound))
        assert ratios[-1] <= 1

    check(result.binding_heat, transfer)
    check(np.hstack((result.node_heat, result.body_heat)), gains)
    check(external, supply)
    check(updated, expected)
    stored = (updated.astype(float) - initial) * capacity
    scale = (abs(initial) + abs(expected)) * capacity
    check(stored, gains + supply, scale)
    check(stored.sum(axis=1), external.astype(float).sum(axis=1), (scale + abs(supply)).sum(axis=1))


@pytest.mark.parametrize('gap', [-18, 18])
@pytest.mark.parametrize('hold_edge', [False, True])
@pytest.mark.parametrize('hold_body', [False, True])
def test_reattachment_ledger(dtype, gap, hold_edge, hold_body):
    bindings = [[0, 1, 2, 0], [3, 2, 1, 0], [2, 1, 0, 1]]
    capacity = np.array([1, 2, 2, 4, 2, 4])
    initial = np.array([0, 0, 0, 0, gap, -gap], dtype=float)
    cloth, bodies = initial[None, :4].astype(dtype), initial[None, 4:].astype(dtype)
    held = np.array([False, hold_edge, hold_edge, True, hold_body, not hold_body])
    for active, fixed in [([True, False, False], held), ([False] * 3, ~held), ([True] * 3, ~held)]:
        result = cloth_rigid_heat(reference_patch(dtype), cloth, capacity[:4], bodies, capacity[4:], bindings,
                                  1, 1, 1, active=active, node_fixed=fixed[:4], body_fixed=fixed[4:])
        transfers = np.zeros(3)
        gains = np.zeros(6)
        for row, (*nodes, body) in enumerate(bindings):
            if active[row]:
                transfers[row] = 3 * initial[4 + body] - initial[nodes].sum()
                gains[nodes] += transfers[row] / 3
                gains[4 + body] -= transfers[row]
        supply = np.where(fixed, -gains, 0)
        expected = initial + (gains + supply) / capacity
        exact(result, transfers, gains[:4], gains[4:], expected[:4], expected[4:], supply[:4], supply[4:])
        cloth, bodies = result.temperature, result.body_temperature
        stored = (np.hstack((cloth, bodies))[0] - initial) * capacity
        np.testing.assert_array_equal(stored, gains + supply)
        assert stored.sum() == result.node_fixed_heat.sum() + result.body_fixed_heat.sum()
        initial = expected


def triangle(dtype, count=1):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0]]], dtype)
    return dict(position=position.repeat(count, axis=0), temperature=np.zeros((count, 3), dtype),
                body_temperature=np.full((count, 1), 6, dtype), capacity=1, body_capacity=1,
                bindings=[[0, 1, 2, 0]], weight=1, resistance=1, dt=1)


def test_fixed_body(dtype):
    result = cloth_rigid_heat_fixed(**triangle(dtype), body_fixed=True)
    expected = [[6], [2, 2, 2], [-6], [2, 2, 2], [6], [0, 0, 0], [6]]
    for actual, values in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, np.array([values], dtype), strict=True)


def test_fixed_release(dtype):
    inputs = triangle(dtype)
    inputs['body_temperature'][:] = 9
    for held, heat, cloth, body, supply in [
        (True, 9, 0, 9, 9), (False, 9, 3, 9, 9), (False, 6, 5, 3, 0), (True, -2, 5, 3, -2),
    ]:
        result = cloth_rigid_heat_fixed(**inputs, node_fixed=held, body_fixed=bool(supply))
        np.testing.assert_array_equal(result.binding_heat, [[heat]])
        np.testing.assert_array_equal(result.temperature, cloth)
        np.testing.assert_array_equal(result.body_temperature, body)
        np.testing.assert_array_equal(result.node_fixed_heat, dtype(-heat / 3) if held else 0)
        np.testing.assert_array_equal(result.body_fixed_heat, supply)
        inputs.update(temperature=result.temperature, body_temperature=result.body_temperature)


def test_partial_hold(dtype):
    inputs = triangle(dtype, 2)
    inputs['temperature'][:, 1] = -0.0
    inputs['capacity'] = [1, np.finfo(dtype).smallest_subnormal, 2]
    with np.errstate(over='raise'):
        result = cloth_rigid_heat_fixed(**inputs, node_fixed=[False, True, False], body_fixed=[[True], [False]])
    np.testing.assert_array_equal(result.temperature, [[2, 0, 1], [2, 0, 1]])
    assert np.signbit(result.temperature[:, 1]).all()
    np.testing.assert_array_equal(result.node_fixed_heat, [[0, -2, 0], [0, -2, 0]])
    np.testing.assert_array_equal(result.body_temperature, [[6], [0]])
    np.testing.assert_array_equal(result.body_fixed_heat, [[6], [0]])


def ledger(inputs, node_fixed, body_fixed, transfers):
    result = cloth_rigid_heat_fixed(**inputs, node_fixed=node_fixed, body_fixed=body_fixed)
    dtype = inputs['temperature'].dtype
    for value in result:
        assert value.dtype == dtype
    old = np.hstack((inputs['temperature'], inputs['body_temperature'])).astype(float)
    capacity = np.hstack([np.broadcast_to(inputs[key], inputs[state].shape) for key, state in
                          [('capacity', 'temperature'), ('body_capacity', 'body_temperature')]]).astype(float)
    fixed = np.hstack((node_fixed, body_fixed))
    incidence = np.zeros((len(inputs['bindings']), old.shape[1]))
    for row, binding in enumerate(inputs['bindings']):
        incidence[row, binding[:3]] = 1 / 3
        incidence[row, inputs['temperature'].shape[1] + binding[3]] = -1
    net = transfers @ incidence
    scale = abs(transfers) @ abs(incidence)
    supply = np.where(fixed, -net, 0)
    stored = net + supply
    expected = old + stored / capacity
    ratios = []

    def check(actual, reference, magnitude=None):
        assert actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if magnitude is None else magnitude))
        ratio = np.max(abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1
        ratios.append(ratio)

    gains = np.hstack((result.node_heat, result.body_heat))
    external = np.hstack((result.node_fixed_heat, result.body_fixed_heat))
    updated = np.hstack((result.temperature, result.body_temperature))
    assert updated[fixed].tobytes() == old.astype(dtype)[fixed].tobytes()
    np.testing.assert_array_equal(external[~fixed], 0)
    np.testing.assert_array_equal(external[fixed], -gains[fixed])
    check(result.binding_heat, transfers)
    check(gains, net, scale)
    check(external, supply, np.where(fixed, scale, 0))
    check(updated, expected)
    change = (updated.astype(float) - old) * capacity
    energy_scale = (abs(old) + abs(expected)) * capacity
    check(change, stored, energy_scale)
    check(change.sum(axis=1), supply.sum(axis=1), energy_scale.sum(axis=1) + abs(supply).sum(axis=1))


@pytest.mark.parametrize('axis', ['gap', 'area', 'resistance'])
def test_scan(dtype, axis):
    count = 33
    inputs = triangle(dtype, count)
    if axis == 'gap':
        inputs['body_temperature'][:, 0] = np.linspace(-12, 12, count)
    elif axis == 'area':
        inputs['position'][:, 2, 1] = np.linspace(0, 4, count)
    else:
        inputs['resistance'] = np.linspace(0.5, 4, count, dtype=dtype)[:, None]
    area = inputs['position'][:, 2, 1:2].astype(float)
    transfers = area * inputs['body_temperature'] / inputs['resistance']
    ledger(inputs, np.tile([True, False, False], (count, 1)), np.ones((count, 1), bool), transfers)


def test_shared_ledger(dtype):
    rng = np.random.default_rng(901)
    count = 129
    position = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]])
    position = (position + rng.uniform(-0.3, 0.3, (count, 4, 3))).astype(dtype)
    bindings = np.array([[0, 1, 2, 0], [1, 3, 2, 0], [2, 1, 0, 1]])
    cloth = rng.uniform(-3, 3, (count, 4)).astype(dtype)
    bodies = rng.uniform(-5, 5, (count, 2)).astype(dtype)
    active = rng.random((count, 3)) > 0.2
    active[0], active[-1] = True, False
    node_fixed = rng.random(cloth.shape) < 0.5
    body_fixed = rng.random(bodies.shape) < 0.5
    node_fixed[0], body_fixed[0] = True, True
    weight = rng.uniform(0, 1, active.shape).astype(dtype)
    resistance = rng.uniform(1, 3, active.shape).astype(dtype)
    dt = rng.uniform(0.1, 0.5, count).astype(dtype)
    inputs = dict(position=position, bindings=bindings, temperature=cloth, body_temperature=bodies,
                  capacity=rng.uniform(1, 4, cloth.shape).astype(dtype), body_capacity=np.array([2, 3], dtype),
                  weight=weight, resistance=resistance, dt=dt, active=active)
    for value in (*inputs.values(), node_fixed, body_fixed):
        value.flags.writeable = False
    transfers = np.zeros(active.shape)
    for env, row in zip(*np.nonzero(active), strict=True):
        nodes, body = bindings[row, :3], bindings[row, 3]
        vertices = position[env, nodes].astype(float)
        edges = vertices[1:] - vertices[0]
        area = np.sqrt(np.linalg.det(edges @ edges.T)) / 2
        gap = bodies[env, body] - cloth[env, nodes].mean(dtype=float)
        transfers[env, row] = area * gap * dt[env] * weight[env, row] / resistance[env, row]
    ledger(inputs, node_fixed, body_fixed, transfers)


def test_unconstrained(dtype):
    inputs = triangle(dtype, 7)
    inputs['temperature'][:, 0] = -0.0
    inputs['active'] = (np.arange(7) % 2 == 0)[:, None]
    old = cloth_rigid_heat(**inputs)
    new = cloth_rigid_heat_fixed(**inputs)
    assert isinstance(old, ClothRigidHeat) and len(old) == 5
    for original, current in zip(old, new[:5], strict=True):
        assert original.tobytes() == current.tobytes()
    np.testing.assert_array_equal(new.node_fixed_heat, 0)
    np.testing.assert_array_equal(new.body_fixed_heat, 0)


@pytest.mark.parametrize('side', ['node', 'body'])
def test_fixed_validation(dtype, side):
    inputs = triangle(dtype)
    with pytest.raises(TypeError):
        cloth_rigid_heat_fixed(**inputs, **{side + '_fixed': 1})
    for invalid in (0, -1, np.inf, np.nan):
        inputs['capacity' if side == 'node' else 'body_capacity'] = invalid
        with pytest.raises(ValueError):
            cloth_rigid_heat_fixed(**inputs, node_fixed=True, body_fixed=True)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_heat import kernel as heat

    if request.param == 'nki':
        def simulate(model, data):
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, heat.BINDING.segment)
            assert info['executed'] == 'simulator'
            assert info['kernel_module'] == ops.label('cloth_rigid_heat', 'kernel')
            return result
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def compiled(model, data):
        kernel = heat.build(model)

        def batch(*ports):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            for name, value in zip(kernel.output_names, outputs, strict=True):
                assert value.dtype == np.float32
                assert value.shape == (128, 1, getattr(data, name).shape[1], 1)
            return outputs

        with patch.object(kernel, 'simulate_batch', new=batch):
            return kernel.simulate(data)
    return compiled


def frame(**changes):
    return dict(position=np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 1]]], np.float32),
                temperature=np.array([[10, 20, 30, -0.]], np.float32), capacity=[1, 2, 3, 4],
                body_temperature=np.array([[44, 8]], np.float32), body_capacity=[5, 6],
                bindings=[[0, 1, 2, 0], [2, 1, 0, 1], [1, 3, 2, 0]],
                weight=[1, 0.5, 0.35], resistance=[2, 1, 1.3], dt=0.5) | changes


def check(execute, inputs, model=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_heat import kernel as heat

    expected = cloth_rigid_heat(**inputs)
    spec, data = heat.bind(**inputs)
    model = spec if model is None else model
    assert model == spec
    before = [getattr(data, name).tobytes() for name in heat.BINDING.reads]
    result = execute(model, data)
    assert 0 < heat.build(model).sbuf_peak <= _conv.CAPACITY
    assert before == [getattr(data, name).tobytes() for name in heat.BINDING.reads]
    env, slot = np.nonzero(data.active)
    energy = expected.binding_heat[env, slot]
    indices = data.bindings[env, slot]
    scales = {}
    for side, name in [('node', 'temperature'), ('body', 'body_temperature')]:
        initial = getattr(data, name)
        scale = np.zeros(initial.shape)
        if side == 'node':
            np.add.at(scale, (env[:, None], indices[:, :3]), abs(energy[:, None] / 3))
        else:
            np.add.at(scale, (env, indices[:, 3]), abs(energy))
        scales[side + '_heat'] = scale
        fixed = getattr(data, side + '_fixed')
        held = fixed | (scale == 0)
        assert getattr(result, name)[held].tobytes() == initial[held].tobytes()
        gain = getattr(result, side + '_heat')
        assert gain[scale == 0].tobytes() == getattr(expected, side + '_heat')[scale == 0].tobytes()
        supply = getattr(result, side + '_fixed_heat')
        assert supply[~fixed].tobytes() == np.zeros_like(supply[~fixed]).tobytes()
        assert supply[fixed].tobytes() == (-gain[fixed]).tobytes()
    silent = expected.binding_heat == 0
    assert result.binding_heat[silent].tobytes() == expected.binding_heat[silent].tobytes()
    for name, target in zip(expected._fields, expected, strict=True):
        actual = getattr(result, name)
        assert target.shape == actual.shape and target.dtype == actual.dtype == np.float32
        error = abs(actual - target.astype(float))
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + scales.get(name, abs(target.astype(float))))
        ratio = (error / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio)
    return result


def test_kernel_two_sides(execute):
    result = check(execute, frame(active=[True, True, False]))
    limit = 16 * float(np.finfo(np.float32).eps)
    np.testing.assert_allclose(result.binding_heat, [[6, -3, 0]], atol=limit, rtol=limit)
    np.testing.assert_allclose(result.node_heat, [[1, 1, 1, 0]], atol=limit, rtol=limit)
    np.testing.assert_allclose(result.body_heat, [[-6, 3]], atol=limit, rtol=limit)


def test_held_with_small_capacity(execute):
    check(execute, frame(bindings=[[0, 1, 3, 1]], weight=1, resistance=2, node_fixed=[False, False, False, True],
                         capacity=[1, 2, 3, np.finfo(np.float32).smallest_subnormal]))


@pytest.mark.parametrize('changes', [
    {},
    dict(node_fixed=[True, False, True, False], body_fixed=[True, False]),
    dict(body_fixed=True, dt=0.125),
    dict(position=np.array([[[1, 0, 0], [2, 0, 0], [4, 0, 0], [1, 2, -3]]], np.float32)),
    dict(active=[False, True, True], bindings=[[-1, 9, 9, 7], [2, 0, 1, 0], [1, 2, 3, 1]],
         resistance=[np.nan, 0.7, 3], weight=[np.inf, 0, 0.8]),
    dict(bindings=np.empty((0, 4), int), weight=[], resistance=[], node_fixed=True, body_fixed=[True, False]),
], ids=['shared', 'held', 'reservoirs', 'collapsed', 'padding', 'empty'])
def test_exchange(execute, changes):
    check(execute, frame(**changes))


@pytest.mark.parametrize('nenv', [7, 129])
def test_environments(execute, nenv):
    rng = np.random.default_rng(136 + nenv)
    inputs = frame(position=rng.normal(size=(nenv, 4, 3)).astype(np.float32),
                   temperature=rng.uniform(-5, 40, (nenv, 4)).astype(np.float32),
                   body_temperature=rng.uniform(-10, 60, (nenv, 2)).astype(np.float32),
                   active=rng.random((nenv, 3)) > 0.25, weight=rng.random((nenv, 3)),
                   resistance=rng.uniform(0.5, 2, (nenv, 3)), dt=np.linspace(0, 0.2, nenv),
                   capacity=rng.uniform(1, 5, (nenv, 4)), body_capacity=rng.uniform(2, 6, (nenv, 2)),
                   node_fixed=rng.random((nenv, 4)) < 0.4, body_fixed=rng.random((nenv, 2)) < 0.5)
    inputs['active'][-1] = True
    check(execute, inputs)


@pytest.mark.simulator
def test_release_and_rebind(execute):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_heat import kernel as heat

    inputs = frame(node_fixed=True, body_fixed=False)
    model, _ = heat.bind(**inputs)
    first = check(execute, inputs, model)
    inputs.update(temperature=first.temperature, body_temperature=first.body_temperature, active=False,
                  resistance=np.nan, weight=np.nan, node_fixed=False)
    released = check(execute, inputs, model)
    inputs['position'][0, 3] = [3, -1, 4]
    inputs.update(temperature=released.temperature, body_temperature=released.body_temperature,
                  bindings=[[3, 0, 2, 1], [1, 2, 3, 0], [0, 1, 3, 1]], active=[True, False, True],
                  resistance=1.75, weight=0.65, body_fixed=True)
    check(execute, inputs, model)
